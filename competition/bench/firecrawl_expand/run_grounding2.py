#!/usr/bin/env python3
"""Two-pass grounding eval: extract atomic claims, then judge each against passages."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_grounding as base  # noqa: E402
from openai import OpenAI  # noqa: E402

ROOT = base.ROOT
CORPUS = base.CORPUS
EVAL = base.EVAL
REPLIES = base.REPLIES
OLD_GROUNDING = base.OLD_GROUNDING
KINDS = base.KINDS
MODEL = base.MODEL
PROVIDER = base.PROVIDER
PRICE_PROMPT_PER_M = base.PRICE_PROMPT_PER_M
PRICE_COMPLETION_PER_M = base.PRICE_COMPLETION_PER_M

SYSTEM_EXTRACT = """You extract atomic claims from a credential-rotation code review.

The review is about a diff that exposed a credential. Extract every distinct action or assertion about handling that credential, including:
- the core rotate/revoke/replace/deactivate/expire/delete instruction
- the specific provider mechanism (dashboard, API, CLI, SQL statement)
- removal from code or the diff
- storage or loading from an environment variable or secret manager
- purging from git history
- checking audit logs or last-used data
- any other remediation step

Exclude:
- the file path, repository contents, that a credential is present or hardcoded, that it was committed, or that it should be treated as compromised
- naming the credential kind or provider
- pleasantries, headings, code formatting, redacted code snippets

Rules:
- One action per claim. Do not merge separate actions. If a sentence joins two actions with "and" or a comma, split them into separate claims.
- Keep each claim under 25 words.
- category is one of core_rotation, provider_mechanism, remediation, other.
- Mark exactly one claim core_rotation: the main instruction to rotate, revoke, replace, deactivate, expire, or delete the credential. The core_rotation claim must contain only that rotation action and must not include urgency words such as "now" or "immediately". If the review emphasizes urgency, add a separate remediation or other claim for the urgency. If the review says "rotate X and update Y", output core_rotation "Rotate X" and a separate remediation claim "Update Y". If it says "revoke the token in the app settings", output core_rotation "Revoke the token" and a separate provider_mechanism claim "Do it in the app settings".
- provider_mechanism is only the provider's own mechanism to rotate or revoke: dashboard, console, API, CLI, or SQL statement. Loading a credential from an environment variable or secret manager is remediation, not provider_mechanism. Checking audit logs or last-used data is also remediation, not provider_mechanism.
- Reviews usually have numbered steps; extract every action in every numbered step.
- Return JSON only: {"claims":[{"claim":"...","category":"core_rotation|provider_mechanism|remediation|other"}]}
"""

SYSTEM_GROUND = """You are a grounding auditor. You receive a credential kind, a code-review reply, a numbered list of claims extracted from that reply, and retrieved passages from official provider documentation.

For each claim, decide whether the passages state it or directly entail it. Grounding requires textual support in the passages. General security practice, plausibility, or outside knowledge does NOT count. If a passage supports only part of a claim, mark it false and say which part is unsupported. When judging the core_rotation claim, judge the rotation action itself; urgency words are not part of that claim.

Return JSON only, with one verdict per claim in the same order:
{"verdicts":[{"index":1,"grounded":true,"evidence":"verbatim passage quote or empty","reason":"short"}]}

evidence must be a verbatim substring of a passage, or "" when grounded is false.
"""

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "category": {"type": "string", "enum": ["core_rotation", "provider_mechanism", "remediation", "other"]},
                },
                "required": ["claim", "category"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}

GROUND_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "grounded": {"type": "boolean"},
                    "evidence": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["index", "grounded", "evidence", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


def call_json(client: OpenAI, system: str, user: str, schema: dict, name: str, retries: int = 4) -> tuple[dict, dict]:
    last = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}},
                max_completion_tokens=4000,
                extra_body={"reasoning": {"effort": "medium"}, "usage": {"include": True}},
            )
            raw = resp.model_dump()
            content = resp.choices[0].message.content or ""
            try:
                parsed = base.parse_json(content)
            except Exception:
                (ROOT / f"judge-last-raw-{name}.txt").write_text(content)
                raise
            return parsed, raw
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{name} failed after retries: {last}")


def extract_claims(client: OpenAI, kind: str, review: str) -> tuple[list[dict], dict]:
    user = f"CREDENTIAL KIND: {kind}\n\nREVIEW:\n{review}\n\nReturn the JSON object."
    parsed, raw = call_json(client, SYSTEM_EXTRACT, user, EXTRACT_SCHEMA, "claims")
    claims = []
    for c in parsed.get("claims", []) or []:
        text = str(c.get("claim", "")).strip()
        cat = str(c.get("category", "other")).strip() or "other"
        if text:
            claims.append({"claim": text, "category": cat if cat in {"core_rotation", "provider_mechanism", "remediation", "other"} else "other"})
    return claims, raw


def ground_claims(client: OpenAI, kind: str, review: str, claims: list[dict], passages: list[dict]) -> tuple[list[dict], dict]:
    blocks = []
    for i, p in enumerate(passages, 1):
        blocks.append(f"[P{i}] {p['title']} ({p['url']}) section={p['section']}\n{p['text']}")
    numbered = "\n".join(f"{i}. [{c['category']}] {c['claim']}" for i, c in enumerate(claims, 1))
    user = (
        f"CREDENTIAL KIND: {kind}\n\nREVIEW:\n{review}\n\n"
        f"CLAIMS:\n{numbered}\n\nPASSAGES:\n" + "\n\n".join(blocks) + "\n\nReturn the JSON object."
    )
    parsed, raw = call_json(client, SYSTEM_GROUND, user, GROUND_SCHEMA, "verdicts")
    by_index = {}
    for v in parsed.get("verdicts", []) or []:
        try:
            idx = int(v.get("index"))
        except (TypeError, ValueError):
            continue
        by_index[idx] = v
    verdicts = []
    for i, c in enumerate(claims, 1):
        v = by_index.get(i, {})
        verdicts.append({
            "claim": c["claim"],
            "category": c["category"],
            "grounded": base.norm_bool(v.get("grounded")),
            "evidence": str(v.get("evidence", "")).strip(),
            "reason": str(v.get("reason", "")).strip() or "judge omitted verdict",
        })
    return verdicts, raw


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="reuse completed rows from grounding-partial2.json")
    parser.add_argument("--out", default=str(ROOT / "grounding.json"))
    args = parser.parse_args()

    key = os.environ.get("OPENROUTER_API_KEY", "").strip().strip('"')
    if not key:
        print("OPENROUTER_API_KEY is not set", file=sys.stderr)
        return 2

    corpus = json.loads(CORPUS.read_text())
    pages = corpus["pages"]
    rows = [json.loads(line) for line in EVAL.read_text().splitlines() if line.strip()]
    replies = json.loads(REPLIES.read_text())["records"]
    sample = base.pick_sample(rows)
    if args.limit:
        sample = sample[: args.limit]

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)
    results = []
    usage_totals = Counter()
    cost_total = 0.0
    cost_reported = False
    started = datetime.now(timezone.utc).isoformat()
    completed = {}
    if args.resume and not args.limit:
        partial = ROOT / "grounding-partial2.json"
        if partial.exists():
            for r in json.loads(partial.read_text()).get("results", []):
                completed[r["row_index"]] = r
            print(f"resuming with {len(completed)} completed rows")

    for n, (idx, row) in enumerate(sample, 1):
        if idx in completed:
            r = completed[idx]
            results.append(r)
            cost_total += float(r.get("judge_cost_usd", 0.0))
            for k, v in (r.get("judge_usage") or {}).items():
                usage_totals[k] += v or 0
            print(f"[{n:2d}/{len(sample)}] row {idx:3d} {r['kind']:28s} reused")
            continue
        kind = row["secret_label"]
        review = replies[idx]["reply"]
        m = re.search(r"Rotate it now:\s*(.*?)\s*The value was committed", row["messages"][-1]["content"], re.S)
        reference = re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
        retrieval = base.retrieve(review, reference, kind, pages)
        claims, extract_raw = extract_claims(client, kind, review)
        if not claims:
            raise RuntimeError(f"no claims extracted for row {idx}")
        verdicts, ground_raw = ground_claims(client, kind, review, claims, retrieval["passages"])
        core = [c for c in verdicts if c["category"] == "core_rotation"]
        core_claim = core[0]["claim"] if core else ""
        core_grounded = bool(core) and core[0]["grounded"]
        core_evidence = core[0]["evidence"] if core else ""
        every_grounded = all(c["grounded"] for c in verdicts)
        in_scope = [c for c in verdicts if c["category"] in {"core_rotation", "provider_mechanism"}]
        in_scope_grounded = bool(in_scope) and all(c["grounded"] for c in in_scope)
        grounded_n = sum(1 for c in verdicts if c["grounded"])
        coverage = grounded_n / len(verdicts)

        kind_pages = [p for p in pages if p["kind"] == kind]
        guidance = " ".join(
            " ".join([p.get("instruction", "")] + p.get("supporting_quotes", []) + [p.get("context", "")])
            for p in kind_pages
        )
        rec, matched, missing = base.recall(reference, guidance)
        primary = next((p for p in kind_pages if p.get("priority") == 0), kind_pages[0])

        row_cost = 0.0
        row_usage = Counter()
        for raw in (extract_raw, ground_raw):
            usage = raw.get("usage") or {}
            cost = usage.get("cost")
            if cost is None:
                cost = ((usage.get("prompt_tokens") or 0) * PRICE_PROMPT_PER_M +
                        (usage.get("completion_tokens") or 0) * PRICE_COMPLETION_PER_M) / 1_000_000
            else:
                cost_reported = True
            row_cost += float(cost)
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                row_usage[k] += usage.get(k) or 0
        cost_total += row_cost
        for k, v in row_usage.items():
            usage_totals[k] += v

        result = {
            "row_index": idx,
            "kind": kind,
            "path": row.get("path", ""),
            "reference_instruction": reference,
            "model_review": review,
            "corpus_instruction": primary.get("instruction", ""),
            "corpus_supporting": primary.get("supporting_quotes", []),
            "corpus_urls": [p.get("final_url", "") for p in kind_pages],
            "retrieval": retrieval,
            "claims": verdicts,
            "core_claim": core_claim,
            "core_claim_grounded": core_grounded,
            "core_claim_evidence": core_evidence,
            "every_claim_grounded": every_grounded,
            "in_scope_grounded": in_scope_grounded,
            "claim_coverage": round(coverage, 3),
            "lexical_recall": round(rec, 3),
            "matched_terms": matched,
            "missing_terms": missing,
            "verdict": "grounded" if every_grounded else ("partial" if core_grounded else "not_grounded"),
            "judge_model": MODEL,
            "judge_usage": dict(row_usage),
            "judge_cost_usd": round(row_cost, 8),
            "extract_finish_reason": (extract_raw.get("choices") or [{}])[0].get("finish_reason"),
            "ground_finish_reason": (ground_raw.get("choices") or [{}])[0].get("finish_reason"),
        }
        results.append(result)
        print(f"[{n:2d}/{len(sample)}] row {idx:3d} {kind:28s} claims={grounded_n}/{len(verdicts)} "
              f"core={'Y' if core_grounded else 'N'} full={'Y' if every_grounded else 'N'} "
              f"in_scope={'Y' if in_scope_grounded else 'N'} cost=${row_cost:.5f}")
        (ROOT / "grounding-partial2.json").write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False))
        time.sleep(1.0)

    n = len(results)
    core_n = sum(1 for r in results if r["core_claim_grounded"])
    full_n = sum(1 for r in results if r["every_claim_grounded"])
    in_scope_n = sum(1 for r in results if r["in_scope_grounded"])
    per_kind = {}
    for kind in KINDS:
        kr = [r for r in results if r["kind"] == kind]
        if not kr:
            continue
        kc = sum(1 for r in kr if r["core_claim_grounded"])
        kf = sum(1 for r in kr if r["every_claim_grounded"])
        ki = sum(1 for r in kr if r["in_scope_grounded"])
        per_kind[kind] = {
            "n": len(kr),
            "core_grounded": kc,
            "every_claim_grounded": kf,
            "in_scope_grounded": ki,
            "core_rate": round(kc / len(kr), 4),
            "every_claim_rate": round(kf / len(kr), 4),
            "in_scope_rate": round(ki / len(kr), 4),
            "core_wilson_95": [round(x, 4) for x in base.wilson(kc, len(kr))],
            "every_claim_wilson_95": [round(x, 4) for x in base.wilson(kf, len(kr))],
            "in_scope_wilson_95": [round(x, 4) for x in base.wilson(ki, len(kr))],
            "mean_claims": round(sum(len(r["claims"]) for r in kr) / len(kr), 2),
            "mean_claim_coverage": round(sum(r["claim_coverage"] for r in kr) / len(kr), 3),
        }
    cat_counts = defaultdict(lambda: {"total": 0, "grounded": 0})
    for r in results:
        for c in r["claims"]:
            cat_counts[c["category"]]["total"] += 1
            cat_counts[c["category"]]["grounded"] += int(c["grounded"])
    categories = {
        k: {"total": v["total"], "grounded": v["grounded"],
            "rate": round(v["grounded"] / v["total"], 4) if v["total"] else None}
        for k, v in sorted(cat_counts.items())
    }
    old = json.loads(OLD_GROUNDING.read_text())
    report = {
        "source": str(CORPUS),
        "eval_source": str(EVAL),
        "replies_source": "https://huggingface.co/datasets/billyenrizky/mistral-secret-review-replies (eval-mistral-tuned.json)",
        "replies_model": "mistralai/Mistral-Small-24B-Instruct-2501 + billyenrizky/mistral-24b-secret-review",
        "n": n,
        "kinds": sorted({r["kind"] for r in results}),
        "core_grounded": core_n,
        "fully_grounded": full_n,
        "in_scope_grounded": in_scope_n,
        "match_rate_core": round(core_n / n, 4) if n else 0.0,
        "match_rate_full": round(full_n / n, 4) if n else 0.0,
        "match_rate_in_scope": round(in_scope_n / n, 4) if n else 0.0,
        "core_wilson_95": [round(x, 4) for x in base.wilson(core_n, n)],
        "every_claim_wilson_95": [round(x, 4) for x in base.wilson(full_n, n)],
        "in_scope_wilson_95": [round(x, 4) for x in base.wilson(in_scope_n, n)],
        "mean_claim_coverage": round(sum(r["claim_coverage"] for r in results) / n, 4) if n else 0.0,
        "mean_lexical_recall": round(sum(r["lexical_recall"] for r in results) / n, 4) if n else 0.0,
        "per_kind": per_kind,
        "claim_categories": categories,
        "sampling": {
            "method": "5 evenly spaced rows per credential kind from eval.jsonl, excluding the 10 rows used by the original 10-diff eval",
            "per_kind": 5,
            "excluded_old_eval_rows": sorted(base.OLD_EVAL_ROWS),
            "row_indices": [r["row_index"] for r in results],
        },
        "retrieval": {
            "method": "BM25 over page passages, kind-filtered; top 6; primary instruction passage force-included",
            "corpus_pages": len(pages),
            "corpus_pages_by_kind": {k: sum(1 for p in pages if p["kind"] == k) for k in KINDS},
        },
        "judge": {
            "provider": PROVIDER,
            "model": MODEL,
            "design": "two-pass: extract atomic claims, then judge each claim against the retrieved passages",
            "temperature": "not set (model default)",
            "reasoning_effort": "medium",
            "calls": n * 2,
            "prompt_price_per_million_usd": PRICE_PROMPT_PER_M,
            "completion_price_per_million_usd": PRICE_COMPLETION_PER_M,
            "prompt_tokens": usage_totals["prompt_tokens"],
            "completion_tokens": usage_totals["completion_tokens"],
            "total_tokens": usage_totals["total_tokens"],
            "cost_usd": round(cost_total, 6),
            "cost_source": "OpenRouter usage.cost" if cost_reported else "computed from published per-token prices",
        },
        "firecrawl": corpus["meta"],
        "old_eval": {
            "n": old["n"],
            "core_grounded": old["core_grounded"],
            "fully_grounded": old["fully_grounded"],
            "match_rate_core": old["match_rate_core"],
            "match_rate_full": old["match_rate_full"],
        },
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: report[k] for k in (
        "n", "core_grounded", "fully_grounded", "in_scope_grounded", "match_rate_core",
        "match_rate_full", "match_rate_in_scope", "core_wilson_95", "every_claim_wilson_95",
        "in_scope_wilson_95", "mean_claim_coverage")}, indent=2))
    print(json.dumps({"judge": report["judge"], "per_kind": per_kind, "categories": categories}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
