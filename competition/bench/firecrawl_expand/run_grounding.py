#!/usr/bin/env python3
"""Ground published tuned secret-review replies in the expanded Firecrawl corpus.

For each sampled held-out diff:
  1. retrieve the top BM25 passages from the corpus pages for that credential kind
     (primary instruction passage force-included),
  2. ask a hosted judge to decompose the review into atomic claims and mark each
     claim grounded only if the retrieved passages state or directly entail it,
  3. record the core rotate-or-revoke verdict, the every-claim verdict, the
     retrieved pages/passages, and the judge token usage and cost.

No diff text or credential value is sent to the judge; only the published tuned
review and retrieved provider documentation are sent.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

import os as _os
ROOT = Path(_os.environ.get("FIRECRAWL_EXPAND_ROOT", "/tmp/firecrawl-expand"))
CORPUS = ROOT / "corpus.json"
EVAL = Path("/Users/billy/Documents/open-spark-kernel/halo-private/competition/data/secret-review/eval.jsonl")
REPLIES = ROOT / "data" / "main-eval-mistral-tuned.json"
OLD_GROUNDING = ROOT / "src" / "old-grounding.json"

MODEL = "openai/gpt-5-mini"
PROVIDER = "OpenRouter"
PRICE_PROMPT_PER_M = 0.25
PRICE_COMPLETION_PER_M = 2.00

OLD_EVAL_ROWS = {0, 1, 2, 3, 4, 6, 7, 9, 16, 18}
KINDS = [
    "AWS access key ID",
    "GitHub personal access token",
    "Stripe secret key",
    "Slack bot token",
    "database password",
    "private key",
]
STOP = set(
    "the a an and or of to in on for with your you it is be as at from that this by are was were will can should "
    "must if then than into not no one value committed treat compromised now also may might use using used".split()
)

SYSTEM = """You audit whether a credential-rotation code review is grounded in official provider documentation.

You receive:
- CREDENTIAL KIND
- REVIEW: a code-review reply about a diff that exposed a credential
- PASSAGES: retrieved excerpts from the provider's own documentation

Decompose the review into atomic claims. A claim is a statement or instruction that asserts something is true or should be done. Include the review's rotation/revocation instruction and its remediation steps. Do NOT output:
- any claim about the diff or repository: the file path, that a credential is present or hardcoded, that it was committed, or that the value should be treated as compromised
- a claim that merely names the credential kind or provider; the kind is given below
- pure pleasantries, headings, and code formatting
- code snippets that only show a redacted replacement (do not treat the snippet as a claim)
Start the claim list at what the review says to do about the exposed credential. Remediation claims about removing the value, loading it from a secret manager or environment, purging history, or checking an audit log ARE in scope; mark them grounded only if the passages support them.

For each claim, decide whether the PASSAGES state it or directly entail it. Grounding requires textual support in the passages. General security practice, plausibility, or your own knowledge does NOT count. If a passage supports only part of the claim, mark it false and say which part is unsupported.

Also identify the review's core rotate-or-revoke claim. The core claim must be only the action, for example "Revoke the token" or "Rotate the key" or "Deactivate the key and issue a new one", without the UI location, API name, or SQL statement. Judge the core claim grounded if the passages support rotating, revoking, replacing, deactivating, expiring, or deleting the credential, even if the passages name a different mechanism. Put the specific mechanism in a separate provider_mechanism claim and judge that claim separately.

Return JSON exactly in this shape:
{
  "claims": [
    {"claim": "...", "category": "core_rotation|provider_mechanism|remediation|other", "grounded": true, "evidence": "verbatim passage quote", "reason": "short"}
  ],
  "core_claim": "...",
  "core_claim_grounded": true,
  "core_claim_evidence": "verbatim passage quote"
}

Rules:
- Use only the PASSAGES as evidence. Do not cite the diff or outside knowledge.
- evidence must be a verbatim substring of a passage, or "" when grounded is false.
- Every claim must have a category. Use core_rotation for the rotate/revoke instruction, provider_mechanism for how the provider implements it (dashboard, API, SQL statement), remediation for removal/storage/history/audit steps, and other only when none fits.
- Keep each claim short and atomic. Do not merge separate actions into one claim.
"""

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "category": {"type": "string", "enum": ["core_rotation", "provider_mechanism", "remediation", "other"]},
                    "grounded": {"type": "boolean"},
                    "evidence": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["claim", "category", "grounded", "evidence", "reason"],
                "additionalProperties": False,
            },
        },
        "core_claim": {"type": "string"},
        "core_claim_grounded": {"type": "boolean"},
        "core_claim_evidence": {"type": "string"},
    },
    "required": ["claims", "core_claim", "core_claim_grounded", "core_claim_evidence"],
    "additionalProperties": False,
}


def clean_text(text: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = text.replace("`", "").replace("**", "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.M)
    return re.sub(r"\s+", " ", text).strip()


def stem(word: str) -> str:
    if word.endswith("ion") and len(word) > 5:
        word = word[:-3]
    if word.endswith("ing") and len(word) > 5:
        word = word[:-3]
    elif word.endswith("ed") and len(word) > 4:
        word = word[:-2]
    elif word.endswith("es") and len(word) > 4:
        word = word[:-2]
    elif word.endswith("s") and len(word) > 3:
        word = word[:-1]
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(w) for w in words if w not in STOP and len(w) >= 3]


def recall(reference: str, guidance: str) -> tuple[float, list[str], list[str]]:
    ref = sorted(set(tokens(reference)))
    got = set(tokens(guidance))
    matched = [t for t in ref if t in got]
    missing = [t for t in ref if t not in got]
    return (len(matched) / len(ref) if ref else 0.0), matched, missing


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def split_page(page: dict) -> list[dict]:
    slug = page["slug"]
    out = []
    text = page.get("instruction", "") + " " + " ".join(page.get("supporting_quotes", []))
    text = re.sub(r"\s+", " ", text).strip()
    if text:
        out.append({"id": f"{slug}#instruction", "page": slug, "url": page.get("final_url", ""),
                    "title": page.get("title", ""), "section": page.get("section", ""), "text": text})
    heading = page.get("section", "")
    buffer: list[str] = []
    sections: list[tuple[str, str]] = []
    for line in page.get("markdown", "").splitlines():
        if re.match(r"^\s{0,3}#{1,6}\s+", line):
            if buffer:
                sections.append((heading, "\n".join(buffer)))
                buffer = []
            heading = clean_text(line.lstrip("#").strip())
        else:
            buffer.append(line)
    if buffer:
        sections.append((heading, "\n".join(buffer)))
    for si, (heading, raw) in enumerate(sections):
        body = clean_text(raw)
        if len(body) < 80:
            continue
        # split into ~1200-char chunks at sentence boundaries
        sentences = re.split(r"(?<=[.!?])\s+", body)
        chunk = ""
        ci = 0
        for sentence in sentences:
            if len(chunk) + len(sentence) + 1 > 1200 and chunk:
                out.append({"id": f"{slug}#s{si}p{ci}", "page": slug, "url": page.get("final_url", ""),
                            "title": page.get("title", ""), "section": heading, "text": chunk.strip()})
                ci += 1
                chunk = ""
            chunk += sentence + " "
        if len(chunk.strip()) >= 80:
            out.append({"id": f"{slug}#s{si}p{ci}", "page": slug, "url": page.get("final_url", ""),
                        "title": page.get("title", ""), "section": heading, "text": chunk.strip()})
    return out


def bm25_rank(query: str, passages: list[dict], k: int = 6) -> list[dict]:
    q = tokens(query)
    if not q:
        return passages[:k]
    docs = [p["tokens"] for p in passages]
    n = len(docs)
    avgdl = sum(len(d) for d in docs) / n if n else 0.0
    df = Counter(term for d in docs for term in set(d))
    k1, b = 1.5, 0.75
    scored = []
    for p, doc in zip(passages, docs):
        tf = Counter(doc)
        score = 0.0
        for term in q:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(doc) / avgdl))
        scored.append((score, p))
    scored.sort(key=lambda x: (-x[0], x[1]["id"]))
    return [dict(p, score=round(s, 4)) for s, p in scored[:k]]


def retrieve(review: str, reference: str, kind: str, pages: list[dict], k: int = 6) -> dict:
    kind_pages = [p for p in pages if p["kind"] == kind]
    passages = []
    for page in kind_pages:
        passages.extend(split_page(page))
    for p in passages:
        p["tokens"] = tokens(p["text"])
    query = f"{kind} {reference} {review}"
    top = bm25_rank(query, passages, k=k)
    primary = next((p for p in kind_pages if p.get("priority") == 0), kind_pages[0])
    primary_id = f"{primary['slug']}#instruction"
    forced = False
    if not any(p["id"] == primary_id for p in top):
        forced_passage = next((p for p in passages if p["id"] == primary_id), None)
        if forced_passage:
            top = top[: k - 1] + [dict(forced_passage, score=0.0)]
            forced = True
    return {
        "method": "BM25 over page passages, kind-filtered; top 6; primary instruction passage force-included",
        "query_chars": len(query),
        "k": k,
        "forced_primary_instruction": forced,
        "passages": [
            {"id": p["id"], "page": p["page"], "url": p["url"], "title": p["title"],
             "section": p["section"], "score": p.get("score", 0.0), "chars": len(p["text"]), "text": p["text"]}
            for p in top
        ],
        "pages": sorted({p["page"] for p in top}),
    }


def pick_sample(rows: list[dict], per_kind: int = 5) -> list[tuple[int, dict]]:
    by_kind = defaultdict(list)
    for idx, row in enumerate(rows):
        by_kind[row["secret_label"]].append(idx)
    picked: list[tuple[int, dict]] = []
    for kind in KINDS:
        idxs = [i for i in by_kind[kind] if i not in OLD_EVAL_ROWS]
        if len(idxs) < per_kind:
            raise SystemExit(f"not enough rows for {kind}: {len(idxs)}")
        positions = [round(q * (len(idxs) - 1)) for q in (0.1, 0.3, 0.5, 0.7, 0.9)]
        chosen = [idxs[p] for p in positions]
        for i in chosen:
            picked.append((i, rows[i]))
    return sorted(picked, key=lambda x: x[0])


def norm_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1"}
    return bool(value)


def parse_json(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
        from json_repair import repair_json
        return json.loads(repair_json(text))


def call_judge(client: OpenAI, kind: str, review: str, passages: list[dict], retries: int = 4) -> tuple[dict, dict]:
    blocks = []
    for i, p in enumerate(passages, 1):
        blocks.append(f"[P{i}] {p['title']} ({p['url']}) section={p['section']}\n{p['text']}")
    user = (
        f"CREDENTIAL KIND: {kind}\n\n"
        f"REVIEW:\n{review}\n\n"
        f"PASSAGES:\n" + "\n\n".join(blocks) + "\n\nReturn the JSON object."
    )
    last_error = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user},
                ],
                response_format={"type": "json_schema", "json_schema": {"name": "grounding_verdict", "strict": True, "schema": JSON_SCHEMA}},
                max_completion_tokens=4000,
                extra_body={"reasoning": {"effort": "medium"}, "usage": {"include": True}},
            )
            raw = resp.model_dump()
            content = resp.choices[0].message.content or ""
            try:
                parsed = parse_json(content)
            except Exception:
                (ROOT / "judge-last-raw.txt").write_text(content)
                raise
            return parsed, raw
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"judge failed after retries: {last_error}")


def normalize_claims(parsed: dict) -> tuple[list[dict], bool, str, bool, str]:
    claims = []
    for c in parsed.get("claims", []) or []:
        claim = str(c.get("claim", "")).strip()
        if not claim:
            continue
        claims.append({
            "claim": claim,
            "category": str(c.get("category", "other")).strip() or "other",
            "grounded": norm_bool(c.get("grounded")),
            "evidence": str(c.get("evidence", "")).strip(),
            "reason": str(c.get("reason", "")).strip(),
        })
    core_claim = str(parsed.get("core_claim", "")).strip()
    core_grounded = norm_bool(parsed.get("core_claim_grounded"))
    if not core_claim:
        core = [c for c in claims if c["category"] == "core_rotation"]
        if core:
            core_claim = core[0]["claim"]
            core_grounded = core[0]["grounded"]
    core_evidence = str(parsed.get("core_claim_evidence", "")).strip()
    return claims, core_grounded, core_claim, core_grounded, core_evidence


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="pilot: only the first N sampled rows")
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
    if len(rows) != len(replies):
        raise SystemExit(f"reply alignment failed: {len(rows)} rows, {len(replies)} replies")

    sample = pick_sample(rows)
    if args.limit:
        sample = sample[: args.limit]

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)
    results = []
    usage_totals = Counter()
    cost_total = 0.0
    cost_reported = False
    started = datetime.now(timezone.utc).isoformat()

    for n, (idx, row) in enumerate(sample, 1):
        kind = row["secret_label"]
        review = replies[idx]["reply"]
        m = re.search(r"Rotate it now:\s*(.*?)\s*The value was committed", row["messages"][-1]["content"], re.S)
        reference = re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
        retrieval = retrieve(review, reference, kind, pages)
        parsed, raw = call_judge(client, kind, review, retrieval["passages"])
        claims, core_grounded, core_claim, _, core_evidence = normalize_claims(parsed)
        every_grounded = bool(claims) and all(c["grounded"] for c in claims)
        grounded_n = sum(1 for c in claims if c["grounded"])
        coverage = grounded_n / len(claims) if claims else 0.0
        kind_pages = [p for p in pages if p["kind"] == kind]
        guidance = " ".join(
            " ".join([p.get("instruction", "")] + p.get("supporting_quotes", []) + [p.get("context", "")])
            for p in kind_pages
        )
        rec, matched, missing = recall(reference, guidance)
        primary = next((p for p in kind_pages if p.get("priority") == 0), kind_pages[0])
        usage = raw.get("usage") or {}
        cost = usage.get("cost")
        if cost is None:
            prompt_tokens = usage.get("prompt_tokens") or 0
            completion_tokens = usage.get("completion_tokens") or 0
            cost = (prompt_tokens * PRICE_PROMPT_PER_M + completion_tokens * PRICE_COMPLETION_PER_M) / 1_000_000
        else:
            cost_reported = True
        cost_total += float(cost)
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage_totals[k] += usage.get(k) or 0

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
            "claims": claims,
            "core_claim": core_claim,
            "core_claim_grounded": core_grounded,
            "core_claim_evidence": core_evidence,
            "every_claim_grounded": every_grounded,
            "claim_coverage": round(coverage, 3),
            "lexical_recall": round(rec, 3),
            "matched_terms": matched,
            "missing_terms": missing,
            "verdict": "grounded" if every_grounded else ("partial" if core_grounded else "not_grounded"),
            "judge_model": MODEL,
            "judge_usage": usage,
            "judge_cost_usd": round(float(cost), 8),
            "judge_raw_finish_reason": (raw.get("choices") or [{}])[0].get("finish_reason"),
        }
        results.append(result)
        print(f"[{n:2d}/{len(sample)}] row {idx:3d} {kind:28s} claims={grounded_n}/{len(claims)} "
              f"core={'Y' if core_grounded else 'N'} full={'Y' if every_grounded else 'N'} cost=${float(cost):.5f}")
        (ROOT / "grounding-partial.json").write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False))
        time.sleep(1.0)

    n = len(results)
    core_n = sum(1 for r in results if r["core_claim_grounded"])
    full_n = sum(1 for r in results if r["every_claim_grounded"])
    per_kind = {}
    for kind in KINDS:
        kr = [r for r in results if r["kind"] == kind]
        if not kr:
            continue
        kc = sum(1 for r in kr if r["core_claim_grounded"])
        kf = sum(1 for r in kr if r["every_claim_grounded"])
        per_kind[kind] = {
            "n": len(kr),
            "core_grounded": kc,
            "every_claim_grounded": kf,
            "core_rate": round(kc / len(kr), 4),
            "every_claim_rate": round(kf / len(kr), 4),
            "core_wilson_95": [round(x, 4) for x in wilson(kc, len(kr))],
            "every_claim_wilson_95": [round(x, 4) for x in wilson(kf, len(kr))],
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
        "match_rate_core": round(core_n / n, 4) if n else 0.0,
        "match_rate_full": round(full_n / n, 4) if n else 0.0,
        "core_wilson_95": [round(x, 4) for x in wilson(core_n, n)],
        "every_claim_wilson_95": [round(x, 4) for x in wilson(full_n, n)],
        "mean_claim_coverage": round(sum(r["claim_coverage"] for r in results) / n, 4) if n else 0.0,
        "mean_lexical_recall": round(sum(r["lexical_recall"] for r in results) / n, 4) if n else 0.0,
        "per_kind": per_kind,
        "claim_categories": categories,
        "sampling": {
            "method": "5 evenly spaced rows per credential kind from eval.jsonl, excluding the 10 rows used by the original 10-diff eval",
            "per_kind": 5,
            "excluded_old_eval_rows": sorted(OLD_EVAL_ROWS),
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
            "temperature": "not set (model default)",
            "reasoning_effort": "medium",
            "calls": n,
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
    out = Path(args.out)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: report[k] for k in (
        "n", "core_grounded", "fully_grounded", "match_rate_core", "match_rate_full",
        "core_wilson_95", "every_claim_wilson_95", "mean_claim_coverage")}, indent=2))
    print(json.dumps({"judge": report["judge"], "per_kind": per_kind, "categories": categories}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
