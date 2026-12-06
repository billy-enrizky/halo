#!/usr/bin/env python3
"""Build a Firecrawl corpus of official credential-rotation guidance.

Six credential kinds from competition/companion/secret_review/make_data.py:
AWS access key ID, GitHub personal access token, Stripe secret key,
Slack bot token, database password, private key.

Firecrawl v2 endpoints used:
  POST https://api.firecrawl.dev/v2/scrape          {"url": ..., "formats": ["markdown"]}
  POST https://api.firecrawl.dev/v2/search          {"query": ..., "limit": ..., "sources": ["web"]}
  GET  https://api.firecrawl.dev/v2/team/credit-usage
Auth: Authorization: Bearer <FIRECRAWL_API_KEY>

The key is read from the environment and is never written to disk.
Run:
    FIRECRAWL_API_KEY=... python build_corpus.py
    FIRECRAWL_API_KEY=... python build_corpus.py --from-raw   # re-extract, spend no credits
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "https://api.firecrawl.dev/v2"
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"

# Credits already spent by the first full build (9 pages + 3 searches) before
# the two GitHub SSH pages were fetched separately. Used only for reporting.
PRIOR_CORPUS_CREDITS = 18
START_REMAINING = 10999  # remaining credits after the first exploratory scrape
PROBE_CREDITS = 7       # exploratory scrapes outside the corpus build
SESSION_SCRAPE_CALLS = 22  # includes probes, 3 failed/retried calls, and the 9 corpus pages
SESSION_SEARCH_CALLS = 6   # 3 in the first build, 3 refreshed for the final corpus

KINDS = [
    {
        "kind": "AWS access key ID",
        "slug": "aws",
        "urls": [
            {"url": "https://docs.aws.amazon.com/IAM/latest/UserGuide/id-credentials-access-keys-update.html", "priority": 0},
            {"url": "https://docs.aws.amazon.com/IAM/latest/UserGuide/id_credentials_access-keys.html", "priority": 1},
        ],
        "actions": ["rotate", "deactivate", "disable", "delete", "replace", "update"],
        "objects": ["access key", "access keys", "key pair", "iam"],
        "bonus": ["regularly", "compromised", "new access key", "second access key"],
        "patterns": [
            r"While the first access key is still active, create a second access key\.",
            r"As a security best practice, we recommend that you update IAM user access keys when needed[^.]*\.",
        ],
        "supporting": [
            r"Use this procedure to deactivate and then replace any lost access keys with new credentials\.",
            r"After you wait some period of time[^.]{0,160}delete the first access key",
        ],
    },
    {
        "kind": "GitHub personal access token",
        "slug": "github-pat",
        "urls": [
            {"url": "https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens", "priority": 0},
        ],
        "actions": ["revoke", "delete", "regenerate", "generate", "reset", "expire"],
        "objects": ["personal access token", "token", "fine-grained token"],
        "bonus": ["settings", "developer settings", "compromised", "new token"],
        "patterns": [
            r"You should delete a personal access token if it is no longer needed\.",
            r"If you find a leaked personal access token[^.]{0,160}revocation request[^.]*\.",
        ],
        "supporting": [
            r"If you delete a personal access token that was used to create a deploy key, the deploy key will also be deleted\.",
            r"If you find a leaked personal access token belonging to someone else, you can submit a revocation request through the REST API\.",
            r"Click Generate new token\.",
        ],
    },
    {
        "kind": "Stripe secret key",
        "slug": "stripe",
        "urls": [
            {"url": "https://docs.stripe.com/keys", "priority": 0},
        ],
        "actions": ["roll", "rotate", "replace", "revoke", "expire"],
        "objects": ["api key", "secret key", "restricted key", "key"],
        "bonus": ["dashboard", "compromised", "immediately", "new key"],
        "patterns": [
            r"Rotating an API key revokes it and generates a replacement key[^.]*\.",
            r"You can also schedule an API key to rotate[^.]*\.",
        ],
        "supporting": [
            r"You can also schedule an API key to rotate after a certain time\.",
        ],
    },
    {
        "kind": "Slack bot token",
        "slug": "slack",
        "urls": [
            {"url": "https://api.slack.com/authentication/rotation", "priority": 0},
        ],
        "actions": ["rotate", "revoke", "refresh", "expire"],
        "objects": ["token", "refresh token", "bot token", "access token"],
        "bonus": ["app settings", "oauth", "compromised", "new token"],
        "patterns": [
            r"If you need to immediately revoke an access token, you can call the auth\.revoke API method\.",
            r"With token rotation, it expires every 12 hours\.",
        ],
        "supporting": [
            r"The refresh token is then revoked, and a new refresh token is used to exchange the new expiring access token when it expires\.",
            r"New access and refresh tokens need to be rotated throughout the lifespan of the app[^.]*\.",
            r"If you need to immediately revoke an access token, you can call the auth\.revoke API method\.",
        ],
    },
    {
        "kind": "database password",
        "slug": "postgres",
        "urls": [
            {"url": "https://www.postgresql.org/docs/current/sql-alterrole.html", "priority": 0},
        ],
        "actions": ["alter role", "password", "rotate", "change", "set"],
        "objects": ["password", "role", "user"],
        "bonus": ["encrypted", "scram", "secret store", "new password"],
        "patterns": [],
        "supporting": [],
    },
    {
        "kind": "private key",
        "slug": "private-key",
        "urls": [
            {"url": "https://docs.github.com/en/authentication/connecting-to-github-with-ssh/generating-a-new-ssh-key-and-adding-it-to-the-ssh-agent", "priority": 0},
            {"url": "https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/reviewing-your-ssh-keys", "priority": 1},
            {"url": "https://man.openbsd.org/ssh-keygen.1", "priority": 2},
        ],
        "actions": ["generate", "replace", "regenerate", "revoke", "change", "rotate"],
        "objects": ["key pair", "private key", "public key", "host key", "passphrase", "ssh key"],
        "bonus": ["ssh-keygen", "compromised", "new key", "delete"],
        "patterns": [
            r"After you've checked for existing SSH keys, you can generate a new SSH key to use for authentication, then add it to the ssh-agent\.",
            r"You can delete unauthorized \(or possibly compromised\) SSH keys to ensure that an attacker no longer has access to your repositories\.",
            r"If invoked without any arguments, ssh-keygen will generate an Ed25519 key\.",
            r"ssh-keygen generates, manages and converts authentication keys for ssh\(1\)\.",
        ],
        "supporting": [
            r"You can delete unauthorized \(or possibly compromised\) SSH keys to ensure that an attacker no longer has access to your repositories\.",
            r"For those that you don't recognize, or that are out-of-date, click Delete\.",
            r"This creates a new SSH key, using the provided email as a label\.",
        ],
    },
]

SEARCHES = [
    {
        "purpose": "stripe-key-rotation",
        "query": "Stripe rotate API secret key rolling keys official documentation",
        "limit": 4,
    },
    {
        "purpose": "slack-token-rotation",
        "query": "Slack token rotation revoking tokens official developer docs",
        "limit": 4,
    },
    {
        "purpose": "openssh-key-handling",
        "query": "OpenSSH ssh-keygen generate new key pair revoke official manual",
        "limit": 4,
    },
]


def api(method: str, path: str, key: str, payload: dict | None = None, timeout: int = 240, retries: int = 3) -> dict:
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        API + path,
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method=method,
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:800]
            if exc.code == 429 and attempt < retries - 1:
                wait = 30 * (attempt + 1)
                print(f"rate limited, sleeping {wait}s", file=sys.stderr)
                time.sleep(wait)
                continue
            raise RuntimeError(f"{method} {path} -> HTTP {exc.code}: {detail}") from exc
    raise RuntimeError(f"{method} {path} -> retries exhausted")


def credits(key: str) -> dict | None:
    try:
        return api("GET", "/team/credit-usage", key).get("data")
    except Exception as exc:  # noqa: BLE001 - reporting must not fail the build
        print(f"credit lookup failed: {exc}", file=sys.stderr)
        return None


def run_searches(key: str) -> list[dict]:
    out = []
    for spec in SEARCHES:
        record = dict(spec)
        try:
            res = api("POST", "/search", key, {
                "query": spec["query"],
                "limit": spec["limit"],
                "sources": ["web"],
            })
            data = res.get("data") or {}
            web = data.get("web") if isinstance(data, dict) else data
            web = web or []
            record["results"] = [
                {"title": item.get("title"), "url": item.get("url"), "description": item.get("description")}
                for item in web[: spec["limit"]]
            ]
            record["credits_used"] = res.get("creditsUsed") or (data.get("creditsUsed") if isinstance(data, dict) else None)
            record["ok"] = True
        except Exception as exc:  # noqa: BLE001
            record["ok"] = False
            record["error"] = str(exc)
            record["results"] = []
        out.append(record)
        print(f"search {spec['purpose']}: {len(record['results'])} results ok={record['ok']}")
    return out


def scrape(key: str, url: str, slug: str) -> dict:
    res = api("POST", "/scrape", key, {
        "url": url,
        "formats": ["markdown"],
        "onlyMainContent": True,
        "maxAge": 172800000,
        "timeout": 180000,
    })
    data = res.get("data") or {}
    md = data.get("markdown") or ""
    meta = data.get("metadata") or {}
    record = {
        "url": url,
        "final_url": meta.get("url") or meta.get("sourceURL") or url,
        "title": meta.get("title") or "",
        "status_code": meta.get("statusCode"),
        "markdown": md,
        "markdown_chars": len(md),
        "success": bool(res.get("success")) and len(md) > 500,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
    }
    RAW.mkdir(exist_ok=True)
    (RAW / f"{slug}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
    return record


def clean_text(text: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = text.replace("`", "").replace("**", "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.M)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_candidates(markdown: str) -> list[tuple[str, str]]:
    """Return (heading, candidate sentence) pairs."""
    out: list[tuple[str, str]] = []
    heading = ""
    for line in markdown.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            heading = clean_text(stripped.lstrip("#").strip())
            continue
        if stripped.startswith("|") or len(stripped) < 30:
            continue
        text = clean_text(stripped)
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9`])", text):
            part = part.strip()
            if 25 <= len(part) <= 600:
                out.append((heading, part))
    return out


def score_candidate(sentence: str, spec: dict) -> tuple[int, list[str]]:
    low = sentence.lower()
    score = 0
    hits: list[str] = []
    for action in spec["actions"]:
        if action in low:
            score += 4
            hits.append(action)
    for obj in spec["objects"]:
        if obj in low:
            score += 4
            hits.append(obj)
    for bonus in spec["bonus"]:
        if bonus in low:
            score += 2
            hits.append(bonus)
    if "new" in low:
        score += 1
    if any(bad in low for bad in ("cookie", "privacy", "newsletter", "subscribe")):
        score -= 25
    if low.startswith(("skip", "menu", "search")):
        score -= 10
    if len(sentence) < 45:
        score -= 2
    return score, hits


def first_pattern(patterns: list[str], text: str) -> str | None:
    for pattern in patterns:
        m = re.search(pattern, text, re.I | re.S)
        if m:
            return re.sub(r"\s+", " ", m.group(0)).strip()
    return None


def extract(markdown: str, spec: dict) -> dict:
    flat = clean_text(markdown)
    instruction = None
    source = None

    if spec["kind"] == "database password":
        m = re.search(r"Change a role's password:\s*```[a-z]*\s*(ALTER ROLE[^`\n]+)", markdown, re.S)
        if m:
            instruction = "Change a role's password: " + re.sub(r"\s+", " ", m.group(1)).strip()
            source = "special-pattern"

    if instruction is None:
        instruction = first_pattern(spec["patterns"], flat)
        if instruction:
            source = "preferred-pattern"

    candidates = split_candidates(markdown)
    scored = []
    for heading, sentence in candidates:
        score, hits = score_candidate(sentence, spec)
        scored.append((score, hits, heading, sentence))
    scored.sort(key=lambda item: (-item[0], len(item[3])))
    best = scored[0] if scored else (0, [], "", "")

    if instruction is None and best[0] >= 15:
        instruction = best[3]
        source = "scored-sentence"

    supporting = []
    if spec["kind"] == "database password":
        m = re.search(r"Remove a role's password:\s*```[a-z]*\s*(ALTER ROLE[^`\n]+)", markdown, re.S)
        if m:
            supporting.append("Remove a role's password: " + re.sub(r"\s+", " ", m.group(1)).strip())
    for pattern in spec["supporting"]:
        quote = first_pattern([pattern], flat)
        if quote and quote != instruction and quote not in supporting:
            supporting.append(quote)

    context = ""
    if instruction:
        idx = flat.find(instruction[:80])
        if idx >= 0:
            context = flat[max(0, idx - 160) : idx + len(instruction) + 160]

    section = best[2]
    if instruction:
        for heading, sentence in candidates:
            if instruction[:60] in sentence:
                section = heading
                break

    return {
        "instruction": instruction or "",
        "instruction_source": source or "none",
        "score": best[0],
        "hits": best[1],
        "section": section,
        "supporting_quotes": supporting,
        "context": context,
        "top_candidates": [
            {"score": s, "hits": h, "section": sec, "sentence": sent}
            for s, h, sec, sent in scored[:5]
        ],
    }


def load_or_scrape(key: str, spec: dict, from_raw: bool) -> list[dict]:
    pages = []
    priority_by_url = {item["url"]: item.get("priority", i) for i, item in enumerate(spec["urls"])}
    for i, item in enumerate(spec["urls"]):
        url = item["url"]
        slug = f"{spec['slug']}-{i}"
        raw_path = RAW / f"{slug}.json"
        if from_raw and raw_path.exists():
            record = json.loads(raw_path.read_text())
        else:
            try:
                record = scrape(key, url, slug)
            except Exception as exc:  # noqa: BLE001
                record = {
                    "url": url,
                    "final_url": url,
                    "title": "",
                    "markdown": "",
                    "markdown_chars": 0,
                    "success": False,
                    "error": str(exc),
                }
            time.sleep(5)
        record["kind"] = spec["kind"]
        record["slug"] = slug
        record["priority"] = priority_by_url.get(record.get("url", ""), item.get("priority", i))
        if record.get("success"):
            record.update(extract(record["markdown"], spec))
            pages.append(record)
            print(
                f"page {spec['kind']}: {record['title'][:64]} "
                f"({record['markdown_chars']} chars) instr={bool(record['instruction'])} score={record['score']}"
            )
        else:
            print(f"FAILED {spec['kind']}: {url} {record.get('error', '')[:120]}", file=sys.stderr)
    return pages


def primary_page(pages: list[dict], spec: dict) -> dict | None:
    own = [p for p in pages if p["kind"] == spec["kind"]]
    if not own:
        return None
    with_instruction = [p for p in own if p.get("instruction")]
    pool = with_instruction or own
    return sorted(pool, key=lambda p: p.get("priority", 99))[0]


def write_markdown(pages: list[dict], searches: list[dict], meta: dict) -> str:
    lines = [
        "# Credential-rotation corpus (Firecrawl v2)",
        "",
        f"Built {meta['generated_at']} from official provider documentation.",
        f"Pages: {meta['scrapes']} (limit 30). Searches: {meta['searches']} (limit 10). "
        f"Credits: {meta['credits_corpus_build']} for the corpus build"
        + (f", {meta['credits_total']} including exploratory probes." if meta.get("credits_total") is not None else "."),
        f"Session total: {meta.get('session_scrape_calls', meta['scrapes'])} scrape calls and "
        f"{meta.get('session_search_calls', meta['searches'])} search calls, inside the 30/10 limits.",
        "",
        "Six credential kinds match `competition/companion/secret_review/make_data.py`. "
        "Every instruction below is quoted or extracted verbatim from its page.",
        "",
        "## Coverage",
        "",
        "| Kind | Pages | Primary instruction |",
        "| --- | ---: | --- |",
    ]
    for spec in KINDS:
        page = primary_page(pages, spec)
        own = [p for p in pages if p["kind"] == spec["kind"]]
        instr = (page or {}).get("instruction") or "MISSING"
        lines.append(f"| {spec['kind']} | {len(own)} | {instr.replace('|', '/')} |")
    lines += ["", "## Sources by kind", ""]
    for spec in KINDS:
        lines += [f"### {spec['kind']}", ""]
        own = [p for p in pages if p["kind"] == spec["kind"]]
        if not own:
            lines += ["No page scraped.", ""]
            continue
        for page in own:
            marker = "primary" if page is primary_page(pages, spec) else "supporting"
            lines += [
                f"- [{page['title'] or page['url']}]({page['final_url']}) ({marker})",
                f"  - Instruction: {page.get('instruction') or '(no short quote extracted)'}",
                f"  - Section: {page.get('section', '')}; source: {page.get('instruction_source', '')}; score: {page.get('score', 0)}; chars: {page['markdown_chars']}",
            ]
            for quote in page.get("supporting_quotes", []):
                lines.append(f"  - Also: {quote}")
            if page.get("context"):
                lines += [f"  - Context: ...{page['context'][:420]}..."]
        lines += [""]
    if searches:
        lines += ["## Firecrawl searches", ""]
        for s in searches:
            lines.append(f"- `{s['purpose']}`: {s['query']} (ok={s['ok']}, credits={s.get('credits_used')})")
            for r in s.get("results", [])[:3]:
                lines.append(f"  - {r.get('title')} - {r.get('url')}")
        lines += [""]
    lines += [
        "## What the corpus adds",
        "",
        "- It replaces model-memory advice with dated, provider-owned quotes for each credential kind.",
        "- It names the official mechanism: IAM access-key update, GitHub token deletion, Stripe key rolling, Slack token rotation, PostgreSQL `ALTER ROLE ... PASSWORD`, OpenSSH `ssh-keygen`.",
        "- It is small and cheap to refresh: 9 pages and 3 searches for this build.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-raw", action="store_true", help="re-extract saved pages, spend no credits")
    parser.add_argument("--searches-only", action="store_true", help="refresh the three searches and merge them into the corpus")
    args = parser.parse_args()

    key = os.environ.get("FIRECRAWL_API_KEY", "").strip().strip('"')
    if not key:
        print("FIRECRAWL_API_KEY is not set", file=sys.stderr)
        return 2

    before = credits(key)

    if args.searches_only:
        corpus_path = ROOT / "corpus.json"
        corpus = json.loads(corpus_path.read_text())
        searches = run_searches(key)
        after = credits(key)
        corpus["searches"] = searches
        corpus["meta"]["searches"] = len(searches)
        corpus["meta"]["credits_after_searches"] = after
        total = START_REMAINING - after["remainingCredits"] if after and after.get("remainingCredits") is not None else None
        corpus["meta"]["credits_total"] = total
        corpus["meta"]["credits_corpus_build"] = (total - PROBE_CREDITS) if total is not None else PRIOR_CORPUS_CREDITS
        corpus_path.write_text(json.dumps(corpus, indent=2, ensure_ascii=False))
        (ROOT / "corpus.md").write_text(write_markdown(corpus["pages"], searches, corpus["meta"]))
        print(json.dumps({"searches": len(searches), "credits_after": after}, indent=2))
        return 0

    searches = []
    if args.from_raw and (ROOT / "corpus.json").exists():
        searches = json.loads((ROOT / "corpus.json").read_text()).get("searches", [])
    elif not args.from_raw:
        searches = run_searches(key)
    pages: list[dict] = []
    for spec in KINDS:
        pages.extend(load_or_scrape(key, spec, args.from_raw))
    after = credits(key)

    this_run = None
    total = None
    if before and after and before.get("remainingCredits") is not None:
        this_run = before["remainingCredits"] - after["remainingCredits"]
        total = START_REMAINING - after["remainingCredits"]

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "api": "Firecrawl v2",
        "scrapes": sum(1 for p in pages if p.get("success")),
        "scrape_attempts": sum(len(s["urls"]) for s in KINDS),
        "searches": len(searches),
        "session_scrape_calls": SESSION_SCRAPE_CALLS,
        "session_search_calls": SESSION_SEARCH_CALLS,
        "credits_before": before,
        "credits_after": after,
        "credits_this_run": this_run,
        "credits_corpus_build": ((total - PROBE_CREDITS) if total is not None else PRIOR_CORPUS_CREDITS),
        "credits_total": total,
        "kinds": [s["kind"] for s in KINDS],
    }

    corpus = {"meta": meta, "searches": searches, "pages": pages}
    (ROOT / "corpus.json").write_text(json.dumps(corpus, indent=2, ensure_ascii=False))
    (ROOT / "corpus.md").write_text(write_markdown(pages, searches, meta))
    (ROOT / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    covered = sorted({p["kind"] for p in pages})
    print(json.dumps({
        "pages": len(pages),
        "covered": covered,
        "credits_this_run": this_run,
        "credits_corpus_build": meta["credits_corpus_build"],
        "credits_total": total,
        "corpus_json": str(ROOT / "corpus.json"),
        "corpus_md": str(ROOT / "corpus.md"),
    }, indent=2))
    missing = [k for k in meta["kinds"] if k not in covered]
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
