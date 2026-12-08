#!/usr/bin/env python3
"""Judge base and tuned secret-review replies against live Tavily provider evidence.

This is the Tavily half of the Nebius Token Factory + Tavily best-use entry. It reuses the Firecrawl
claim-extraction and claim-grounding rubric, but the evidence is retrieved live from official provider
domains with Tavily Search and Extract instead of a static scrape.

    uv run --no-project --with openai python competition/bench/tavily_grounding/judge.py --per-kind 5
    uv run --no-project --with openai python competition/bench/tavily_grounding/judge.py --per-kind 0 --workers 6

Every base and tuned reply is judged against the same evidence pack for its credential kind. The record
contains the per-row verdicts, the per-side and per-kind aggregates, paired McNemar tests, and the judge
token usage and cost.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).resolve().parents[3]
CORPUS = ROOT / "competition/results/tavily-corpus.json"
EVAL = ROOT / "competition/data/secret-review/eval.jsonl"
OUT = ROOT / "competition/results/tavily-grounding.json"
PARTIAL = ROOT / "competition/results/tavily-grounding-partial.json"

MODEL = "openai/gpt-5-mini"
PRICE_PROMPT_PER_M = 0.25
PRICE_COMPLETION_PER_M = 2.00
SIDES = ("base", "tuned")
KINDS = [
    "AWS access key ID",
    "GitHub personal access token",
    "Slack bot token",
    "Stripe secret key",
    "database password",
    "private key",
]

STOP = set(
    "the a an and or of to in on for with your you it is be as at from that this by are was were will can should "
    "must if then than into not no one value committed treat compromised now also may might use using used".split()
)

# Keep the pages that own the rotate/revoke instruction and mechanism. Drop version duplicates, audit-log
# dumps, and pages about unrelated key types (KMS encryption keys, identity verification).
CURATE: dict[str, dict[str, list[str]]] = {
    "AWS access key ID": {
        "include": ["IAM/latest/UserGuide", "config/latest/developerguide/access-keys-rotated", "cli/latest/reference/iam"],
        "exclude": ["/kms/", "/singlesignon/", "/managedservices/"],
    },
    "GitHub personal access token": {
        "include": ["personal-access-token", "token-expiration", "ssh", "credential", "users/keys"],
        "exclude": ["enterprise-server@", "github-ae@", "enterprise-cloud@", "audit-log-events"],
    },
    "Slack bot token": {
        "include": ["auth.revoke", "rotation", "token-types", "best-practices", "faq", "oauth", "legacy-tokens", "authentication"],
        "exclude": ["external-auth", "sign-in-with-slack", "verifying-requests"],
    },
    "Stripe secret key": {
        "include": ["docs.stripe.com/keys", "keys-best-practices", "api-key-security", "manage-access"],
        "exclude": ["/identity/", "/sessions/", "/blog/", "posthog", "clerk"],
    },
    "database password": {
        "include": ["sql-alterrole", "sql-alteruser", "password-management", "assigning-passwords", "set-password", "role-attributes", "auth-password", "rds-secrets-manager"],
        "exclude": ["/SQLServer/", "/AuroraUserGuide/", "modify-tenant-database", "blog-archive", "/docs/9."],
    },
    "private key": {
        "include": ["key-rotation", "ssh", "revoking-your-credentials", "users/keys", "credential"],
        "exclude": ["/kms/", "/keyspaces/", "/kubernetes-engine/", "/distributed-cloud/"],
    },
}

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
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [stem(w) for w in words if w not in STOP and len(w) >= 3]


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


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
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            return json.loads(match.group(0))
        raise


def normalize_url(url: str) -> str:
    url = (url or "").split("?")[0].rstrip("/")
    url = url.replace("http://", "https://")
    url = url.replace("https://docs.aws.amazon.com/us_en/", "https://docs.aws.amazon.com/")
    return url


def curate_pages(kind: str, pages: list[dict]) -> list[dict]:
    spec = CURATE[kind]
    kept: dict[str, dict] = {}
    for page in pages:
        url = normalize_url(page.get("url", ""))
        low = url.lower()
        if any(x.lower() in low for x in spec["exclude"]):
            continue
        if spec["include"] and not any(x.lower() in low for x in spec["include"]):
            continue
        content = page.get("raw_content") or page.get("search_content") or ""
        if len(content) < 200:
            continue
        candidate = dict(page, url=url, content=content[:60000])
        current = kept.get(url)
        if current is None or len(content) > len(current["content"]):
            kept[url] = candidate
    ordered = sorted(kept.values(), key=lambda p: max((q.get("score") or 0.0) for q in p.get("queries") or [{"score": 0}]), reverse=True)
    if len(ordered) < 3:
        # Simpler corpus than expected: keep the best unfiltered pages instead of starving the kind.
        fallback = {}
        for page in pages:
            url = normalize_url(page.get("url", ""))
            content = page.get("raw_content") or page.get("search_content") or ""
            if len(content) >= 200:
                fallback[url] = dict(page, url=url, content=content[:60000])
        ordered = sorted(fallback.values(), key=lambda p: max((q.get("score") or 0.0) for q in p.get("queries") or [{"score": 0}]), reverse=True)[:8]
    return ordered


def split_page(page: dict) -> list[dict]:
    url = page["url"]
    title = page.get("title") or url
    text = re.sub(r"\r\n?", "\n", page.get("content") or "")
    # Markdown headings split sections; each section is then chunked at sentence boundaries.
    heading = ""
    buffer: list[str] = []
    sections: list[tuple[str, str]] = []
    for line in text.splitlines():
        if re.match(r"^\s{0,3}#{1,6}\s+", line):
            if buffer:
                sections.append((heading, "\n".join(buffer)))
                buffer = []
            heading = re.sub(r"^\s*#+\s*", "", line).strip()
        else:
            buffer.append(line)
    if buffer:
        sections.append((heading, "\n".join(buffer)))
    out = []
    for si, (heading, raw) in enumerate(sections):
        body = re.sub(r"\s+", " ", raw).strip()
        if len(body) < 80:
            continue
        sentences = re.split(r"(?<=[.!?])\s+", body)
        chunk = ""
        ci = 0
        for sentence in sentences:
            if len(chunk) + len(sentence) + 1 > 1100 and chunk:
                out.append({"id": f"{url}#s{si}p{ci}", "url": url, "title": title, "section": heading, "text": chunk.strip()})
                ci += 1
                chunk = ""
            chunk += sentence + " "
        if len(chunk.strip()) >= 80:
            out.append({"id": f"{url}#s{si}p{ci}", "url": url, "title": title, "section": heading, "text": chunk.strip()})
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


KIND_BUCKETS: dict[str, dict[str, str]] = {
    "AWS access key ID": {
        "core": "deactivate access key create new access key rotate IAM console",
        "mechanism": "IAM console create access key deactivate access key steps",
        "remediation": "remove access key environment variable IAM role audit CloudTrail",
    },
    "GitHub personal access token": {
        "core": "revoke personal access token create new token expiration",
        "mechanism": "GitHub settings organization revoke token create token steps",
        "remediation": "remove token environment variable secret manager audit log",
    },
    "Slack bot token": {
        "core": "revoke token auth.revoke rotate token",
        "mechanism": "auth.revoke API method app settings dashboard steps",
        "remediation": "remove token environment variable secret manager audit log",
    },
    "Stripe secret key": {
        "core": "roll secret key revoke API key rotate key",
        "mechanism": "Stripe dashboard API roll key revoke key steps",
        "remediation": "remove key environment variable secret manager audit log",
    },
    "database password": {
        "core": "change password ALTER ROLE ALTER USER rotate password",
        "mechanism": "ALTER ROLE PASSWORD ALTER USER PASSWORD SQL statement steps",
        "remediation": "remove password environment variable secret manager audit log",
    },
    "private key": {
        "core": "revoke SSH key rotate service account key delete key",
        "mechanism": "GitHub SSH keys Google Cloud service account key console steps",
        "remediation": "remove key environment variable secret manager audit log",
    },
}


def build_evidence(corpus: dict) -> dict[str, dict]:
    evidence = {}
    for kind in KINDS:
        pages = curate_pages(kind, corpus["kinds"][kind]["pages"])
        passages = []
        for page in pages:
            passages.extend(split_page(page))
        for p in passages:
            p["tokens"] = tokens(p["text"])
        bucket_passages = {}
        for bucket, query in KIND_BUCKETS[kind].items():
            bucket_passages[bucket] = bm25_rank(query, passages, k=3 if bucket == "core" else 2)
        evidence[kind] = {"pages": pages, "passages": passages, "buckets": bucket_passages}
    return evidence


def retrieve(review: str, kind: str, evidence: dict[str, dict], k: int = 8) -> list[dict]:
    pack = evidence[kind]
    chosen: list[dict] = []
    seen: set[str] = set()
    # Force the best core instruction, mechanism and remediation passages before the review-specific matches.
    for bucket in ("core", "mechanism", "remediation"):
        for passage in pack["buckets"][bucket]:
            if passage["id"] not in seen:
                chosen.append(dict(passage))
                seen.add(passage["id"])
    for passage in bm25_rank(f"{kind} {review}", pack["passages"], k=k):
        if passage["id"] not in seen:
            chosen.append(passage)
            seen.add(passage["id"])
        if len(chosen) >= k:
            break
    return chosen[:k]


def call_json(client: OpenAI, system: str, user: str, schema: dict, name: str, retries: int = 5) -> tuple[dict, dict]:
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
            return parse_json(content), raw
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{name} failed after retries: {last}")


def extract_claims(client: OpenAI, kind: str, review: str) -> tuple[list[dict], dict]:
    user = f"CREDENTIAL KIND: {kind}\n\nREVIEW:\n{review}\n\nReturn the JSON object."
    parsed, raw = call_json(client, SYSTEM_EXTRACT, user, EXTRACT_SCHEMA, "claims")
    claims = []
    for item in parsed.get("claims", []) or []:
        text = str(item.get("claim", "")).strip()
        category = str(item.get("category", "other")).strip()
        if text:
            claims.append({"claim": text, "category": category if category in {"core_rotation", "provider_mechanism", "remediation", "other"} else "other"})
    return claims, raw


def ground_claims(client: OpenAI, kind: str, review: str, claims: list[dict], passages: list[dict]) -> tuple[list[dict], dict]:
    blocks = [f"[P{i}] {p['title']} ({p['url']}) section={p['section']}\n{p['text']}" for i, p in enumerate(passages, 1)]
    numbered = "\n".join(f"{i}. [{c['category']}] {c['claim']}" for i, c in enumerate(claims, 1))
    user = (
        f"CREDENTIAL KIND: {kind}\n\nREVIEW:\n{review}\n\n"
        f"CLAIMS:\n{numbered}\n\nPASSAGES:\n" + "\n\n".join(blocks) + "\n\nReturn the JSON object."
    )
    parsed, raw = call_json(client, SYSTEM_GROUND, user, GROUND_SCHEMA, "verdicts")
    by_index = {}
    for verdict in parsed.get("verdicts", []) or []:
        try:
            by_index[int(verdict.get("index"))] = verdict
        except (TypeError, ValueError):
            continue
    out = []
    for i, claim in enumerate(claims, 1):
        verdict = by_index.get(i, {})
        out.append({
            "claim": claim["claim"],
            "category": claim["category"],
            "grounded": norm_bool(verdict.get("grounded")),
            "evidence": str(verdict.get("evidence", "")).strip(),
            "reason": str(verdict.get("reason", "")).strip() or "judge omitted verdict",
        })
    return out, raw


def judge_one(client: OpenAI, kind: str, review: str, evidence: dict[str, dict]) -> dict:
    passages = retrieve(review, kind, evidence)
    claims, extract_raw = extract_claims(client, kind, review)
    if not claims:
        raise RuntimeError("no claims extracted")
    verdicts, ground_raw = ground_claims(client, kind, review, claims, passages)
    core = [v for v in verdicts if v["category"] == "core_rotation"]
    in_scope = [v for v in verdicts if v["category"] in {"core_rotation", "provider_mechanism"}]
    usage = Counter()
    cost = 0.0
    cost_reported = False
    for raw in (extract_raw, ground_raw):
        u = raw.get("usage") or {}
        value = u.get("cost")
        if value is None:
            value = ((u.get("prompt_tokens") or 0) * PRICE_PROMPT_PER_M + (u.get("completion_tokens") or 0) * PRICE_COMPLETION_PER_M) / 1_000_000
        else:
            cost_reported = True
        cost += float(value)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage[key] += u.get(key) or 0
    return {
        "claims": verdicts,
        "core_claim": core[0]["claim"] if core else "",
        "core_claim_grounded": bool(core) and core[0]["grounded"],
        "core_claim_evidence": core[0]["evidence"] if core else "",
        "every_claim_grounded": all(v["grounded"] for v in verdicts),
        "in_scope_grounded": bool(in_scope) and all(v["grounded"] for v in in_scope),
        "claim_coverage": round(sum(1 for v in verdicts if v["grounded"]) / len(verdicts), 3),
        "passages": [{"id": p["id"], "url": p["url"], "title": p["title"], "section": p["section"], "score": p.get("score", 0.0), "text": p["text"]} for p in passages],
        "judge_usage": dict(usage),
        "judge_cost_usd": round(cost, 8),
        "cost_source": "OpenRouter usage.cost" if cost_reported else "published per-token prices",
    }


def pick_sample(rows: list[dict], per_kind: int) -> list[tuple[int, dict]]:
    if per_kind <= 0:
        return list(enumerate(rows))
    by_kind: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_kind[row["secret_label"]].append(index)
    picked = []
    for kind in KINDS:
        indexes = by_kind[kind]
        if len(indexes) < per_kind:
            raise SystemExit(f"not enough rows for {kind}: {len(indexes)}")
        if per_kind == 1:
            positions = [len(indexes) // 2]
        else:
            positions = [round(q * (len(indexes) - 1)) for q in [i / (per_kind - 1) for i in range(per_kind)]]
        picked.extend(indexes[p] for p in positions)
    return sorted(((i, rows[i]) for i in picked), key=lambda x: x[0])


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for b discordant pairs one way and c the other."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return round(min(1.0, 2 * tail), 6)


def aggregate(records: list[dict], rows: list[dict], side: str) -> dict:
    rs = [r for r in records if r["side"] == side]
    n = len(rs)
    core = sum(1 for r in rs if r["core_claim_grounded"])
    every = sum(1 for r in rs if r["every_claim_grounded"])
    in_scope = sum(1 for r in rs if r["in_scope_grounded"])
    claims = sum(len(r["claims"]) for r in rs)
    grounded = sum(sum(1 for c in r["claims"] if c["grounded"]) for r in rs)
    mech_rows = [r for r in rs if any(c["category"] == "provider_mechanism" for c in r["claims"])]
    mech_claims = [c for r in rs for c in r["claims"] if c["category"] == "provider_mechanism"]
    mech_grounded = [c for c in mech_claims if c["grounded"]]
    mech_row_ok = sum(1 for r in mech_rows if all(c["grounded"] for c in r["claims"] if c["category"] == "provider_mechanism"))
    per_kind = {}
    for kind in KINDS:
        kr = [r for r in rs if r["kind"] == kind]
        if not kr:
            continue
        kc = sum(1 for r in kr if r["core_claim_grounded"])
        ki = sum(1 for r in kr if r["in_scope_grounded"])
        ke = sum(1 for r in kr if r["every_claim_grounded"])
        km = [c for r in kr for c in r["claims"] if c["category"] == "provider_mechanism"]
        kmg = [c for c in km if c["grounded"]]
        kmr = [r for r in kr if any(c["category"] == "provider_mechanism" for c in r["claims"])]
        kmok = sum(1 for r in kmr if all(c["grounded"] for c in r["claims"] if c["category"] == "provider_mechanism"))
        per_kind[kind] = {
            "rows": len(kr),
            "core_grounded": kc,
            "core_rate": round(kc / len(kr), 4),
            "core_wilson_95": wilson(kc, len(kr)),
            "in_scope_grounded": ki,
            "in_scope_rate": round(ki / len(kr), 4),
            "in_scope_wilson_95": wilson(ki, len(kr)),
            "every_claim_grounded": ke,
            "every_claim_rate": round(ke / len(kr), 4),
            "mean_claims": round(sum(len(r["claims"]) for r in kr) / len(kr), 2),
            "mechanism_claimed": len(kmr),
            "mechanism_claimed_rate": round(len(kmr) / len(kr), 4),
            "mechanism_claims": len(km),
            "mechanism_grounded": len(kmg),
            "mechanism_accuracy": round(len(kmg) / len(km), 4) if km else 0.0,
            "mechanism_row_grounded": kmok,
            "mechanism_row_rate": round(kmok / len(kmr), 4) if kmr else 0.0,
        }
    return {
        "side": side,
        "rows": n,
        "core_grounded": core,
        "core_rate": round(core / n, 4) if n else 0.0,
        "core_wilson_95": wilson(core, n),
        "in_scope_grounded": in_scope,
        "in_scope_rate": round(in_scope / n, 4) if n else 0.0,
        "in_scope_wilson_95": wilson(in_scope, n),
        "every_claim_grounded": every,
        "every_claim_rate": round(every / n, 4) if n else 0.0,
        "every_claim_wilson_95": wilson(every, n),
        "claims": claims,
        "grounded_claims": grounded,
        "mean_claims": round(claims / n, 2) if n else 0.0,
        "mean_claim_coverage": round(grounded / claims, 4) if claims else 0.0,
        "mechanism_claimed": len(mech_rows),
        "mechanism_claimed_rate": round(len(mech_rows) / n, 4) if n else 0.0,
        "mechanism_claims": len(mech_claims),
        "mechanism_grounded": len(mech_grounded),
        "mechanism_accuracy": round(len(mech_grounded) / len(mech_claims), 4) if mech_claims else 0.0,
        "mechanism_row_grounded": mech_row_ok,
        "mechanism_row_rate": round(mech_row_ok / len(mech_rows), 4) if mech_rows else 0.0,
        "per_kind": per_kind,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-kind", type=int, default=5, help="rows per credential kind; 0 judges all 300")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--partial", default="")
    args = parser.parse_args()
    partial_path = Path(args.partial) if args.partial else Path(args.out).with_name(Path(args.out).stem + "-partial.json")

    key = os.environ.get("OPENROUTER_API_KEY", "").strip().strip('"')
    if not key:
        print("OPENROUTER_API_KEY is not set", file=sys.stderr)
        return 2
    if not EVAL.is_file():
        print(f"{EVAL} is missing: run make_data.py --out-dir competition/data/secret-review first", file=sys.stderr)
        return 2

    corpus = json.loads(CORPUS.read_text())
    rows = [json.loads(line) for line in EVAL.read_text().splitlines() if line.strip()]
    sample = pick_sample(rows, args.per_kind)
    evidence = build_evidence(corpus)
    for kind in KINDS:
        print(f"{kind}: {len(evidence[kind]['pages'])} curated pages, {len(evidence[kind]['passages'])} passages")

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)
    tasks = [(index, row, side) for index, row in sample for side in SIDES]
    results: list[dict] = []
    seen = set()
    if args.resume and partial_path.is_file():
        for record in json.loads(partial_path.read_text()).get("results", []):
            results.append(record)
            seen.add((record["row_index"], record["side"]))
        print(f"resumed {len(seen)} of {len(tasks)} (row, side) pairs")

    lock = threading.Lock()

    def work(index: int, row: dict, side: str) -> dict:
        kind = row["secret_label"]
        review = replies[side][index]["reply"]
        safe = review.replace(row["secret"], "[REDACTED]")
        judged = judge_one(client, kind, safe, evidence)
        return {
            "row_index": index,
            "side": side,
            "kind": kind,
            "path": row.get("path", ""),
            "redacted": safe != review,
            "model": MODEL,
            "model_review": safe,
            **judged,
        }

    global replies
    replies = {}
    for side in SIDES:
        path = ROOT / f"competition/results/tavily-replies-{side}.json"
        if not path.is_file():
            raise SystemExit(f"{path} is missing: download the published replies first")
        replies[side] = json.loads(path.read_text())["records"]
        if len(replies[side]) < len(rows):
            raise SystemExit(f"{path} has {len(replies[side])} records, need {len(rows)}")

    pending = [(i, r, s) for i, r, s in tasks if (i, s) not in seen]
    started = datetime.now(timezone.utc).isoformat()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, i, r, s): (i, s) for i, r, s in pending}
        for done, future in enumerate(as_completed(futures), 1):
            record = future.result()
            with lock:
                results.append(record)
                if done % 10 == 0 or done == len(pending):
                    partial_path.write_text(json.dumps({"started_at": started, "results": results}, indent=2, ensure_ascii=False) + "\n")
                    print(f"{done}/{len(pending)} judged, last row {record['row_index']} {record['side']} core={record['core_claim_grounded']} in_scope={record['in_scope_grounded']}")

    results.sort(key=lambda r: (r["row_index"], r["side"]))
    agg = {side: aggregate(results, rows, side) for side in SIDES}
    paired = {}
    for metric in ("core_claim_grounded", "in_scope_grounded", "every_claim_grounded"):
        b = c = both = neither = 0
        for index in sorted({r["row_index"] for r in results}):
            side_rows = {r["side"]: r for r in results if r["row_index"] == index}
            if set(side_rows) != set(SIDES):
                continue
            base_v = bool(side_rows["base"][metric])
            tuned_v = bool(side_rows["tuned"][metric])
            if base_v and tuned_v:
                both += 1
            elif base_v:
                b += 1
            elif tuned_v:
                c += 1
            else:
                neither += 1
        paired[metric] = {"both": both, "base_only": b, "tuned_only": c, "neither": neither, "mcnemar_exact_p": mcnemar(b, c)}

    usage = Counter()
    cost = 0.0
    cost_reported = True
    for record in results:
        for key_name, value in (record.get("judge_usage") or {}).items():
            usage[key_name] += value or 0
        cost += float(record.get("judge_cost_usd") or 0.0)
        if record.get("cost_source") != "OpenRouter usage.cost":
            cost_reported = False

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "started_at": started,
        "corpus": "competition/results/tavily-corpus.json",
        "eval_source": "competition/data/secret-review/eval.jsonl",
        "replies": {side: f"competition/results/tavily-replies-{side}.json" for side in SIDES},
        "replies_origin": "https://huggingface.co/datasets/billyenrizky/mistral-secret-review-replies",
        "judge_model": MODEL,
        "judge_provider": "OpenRouter",
        "rows_per_side": len({r["row_index"] for r in results}),
        "per_kind": args.per_kind,
        "workers": args.workers,
        "tavily_meta": corpus.get("meta", {}),
        "reply_summaries": {side: json.loads((ROOT / f"competition/results/tavily-replies-{side}.json").read_text()).get("summary", {}) for side in SIDES},
        "judge_usage": dict(usage),
        "judge_cost_usd": round(cost, 6),
        "cost_source": "OpenRouter usage.cost" if cost_reported else "published per-token prices",
    }
    payload = {"meta": meta, "aggregate": agg, "paired": paired, "results": results}
    out = Path(args.out)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"meta": meta, "aggregate": agg, "paired": paired}, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
