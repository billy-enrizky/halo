#!/usr/bin/env python3
"""Build a live official-docs corpus with Tavily Search and Extract.

The secret-review companion needs provider-owned rotate/revoke evidence for six credential kinds.
Firecrawl built a 17-page static corpus. This script asks Tavily for the current official pages,
extracts the full text, and records every query, URL, page and credit estimate so a judge can rerun it.

    uv run --no-project --with tavily-python python competition/bench/tavily_grounding/build_corpus.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from tavily import TavilyClient

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "competition/results/tavily-corpus.json"
FIRECRAWL = ROOT / "competition/results/firecrawl-corpus.json"

# Advanced search is billed at 2 credits per call; Extract is billed at 1 credit per 5 URLs.
SEARCH_CREDITS = 2
EXTRACT_CREDITS_PER_URL = 0.2

KINDS: dict[str, dict] = {
    "AWS access key ID": {
        "domains": ["docs.aws.amazon.com"],
        "queries": [
            "How to rotate an AWS IAM access key in the console",
            "Deactivate and delete an IAM access key",
            "AWS IAM access key last used and audit",
        ],
    },
    "GitHub personal access token": {
        "domains": ["docs.github.com"],
        "queries": [
            "Revoke a GitHub personal access token",
            "GitHub personal access token expiration and rotation",
            "GitHub audit log personal access token events",
        ],
    },
    "Slack bot token": {
        "domains": ["api.slack.com", "slack.com"],
        "queries": [
            "Slack auth.revoke revoke a token",
            "Slack token rotation",
            "Slack app credentials rotate client secret signing secret",
        ],
    },
    "Stripe secret key": {
        "domains": ["docs.stripe.com", "stripe.com"],
        "queries": [
            "Rotate a Stripe secret key",
            "Stripe API keys best practices roll keys",
            "Stripe revoke or delete an API key",
        ],
    },
    "database password": {
        "domains": ["postgresql.org", "dev.mysql.com", "docs.aws.amazon.com"],
        "queries": [
            "PostgreSQL ALTER ROLE password",
            "MySQL ALTER USER password",
            "Rotate an Amazon RDS master user password",
        ],
    },
    "private key": {
        "domains": ["docs.github.com", "cloud.google.com", "docs.aws.amazon.com"],
        "queries": [
            "Remove an SSH key from GitHub",
            "Rotate a Google Cloud service account key",
            "Rotate an AWS access key pair",
        ],
    },
}


def normalise(text: str) -> str:
    text = re.sub(r"\r\n?", "\n", text or "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-results", type=int, default=6)
    parser.add_argument("--extract-per-kind", type=int, default=4)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    key = os.environ.get("TAVILY_API_KEY", "").strip().strip('"')
    if not key:
        print("TAVILY_API_KEY is not set", file=sys.stderr)
        return 2
    client = TavilyClient(api_key=key)

    firecrawl_urls: set[str] = set()
    if FIRECRAWL.is_file():
        firecrawl_urls = {p.get("final_url", "") for p in json.loads(FIRECRAWL.read_text()).get("pages", [])}

    corpus = {
        "meta": {
            "built_at": datetime.now(timezone.utc).isoformat(),
            "api": "Tavily Search + Extract",
            "search_depth": "advanced",
            "max_results": args.max_results,
            "extract_per_kind": args.extract_per_kind,
            "search_calls": 0,
            "extract_calls": 0,
            "urls_extracted": 0,
            "credits_estimate": 0.0,
            "credit_policy": "advanced search 2 credits per call; extract 1 credit per 5 URLs",
        },
        "kinds": {},
    }

    for kind, spec in KINDS.items():
        pages: dict[str, dict] = {}
        searches = []
        for query in spec["queries"]:
            response = client.search(
                query,
                search_depth="advanced",
                max_results=args.max_results,
                include_domains=spec["domains"],
                include_raw_content=False,
                include_answer=False,
            )
            corpus["meta"]["search_calls"] += 1
            corpus["meta"]["credits_estimate"] += SEARCH_CREDITS
            searches.append({"query": query, "response_time": response.get("response_time"), "request_id": response.get("request_id"), "n": len(response.get("results") or [])})
            for rank, result in enumerate(response.get("results") or []):
                url = result.get("url") or ""
                if not url:
                    continue
                page = pages.setdefault(
                    url,
                    {
                        "kind": kind,
                        "url": url,
                        "title": result.get("title") or "",
                        "score": result.get("score") or 0.0,
                        "queries": [],
                        "search_content": normalise(result.get("content") or ""),
                        "raw_content": "",
                        "in_firecrawl_corpus": url in firecrawl_urls,
                    },
                )
                page["queries"].append({"query": query, "rank": rank + 1, "score": result.get("score") or 0.0})
                if not page["title"]:
                    page["title"] = result.get("title") or ""

        # Extract the strongest unique pages so the judge sees the full official text, not only the snippet.
        ordered = sorted(pages.values(), key=lambda p: max((q.get("score") or 0.0) for q in p["queries"]), reverse=True)
        to_extract = [p["url"] for p in ordered[: args.extract_per_kind]]
        if to_extract:
            extracted = client.extract(to_extract)
            corpus["meta"]["extract_calls"] += 1
            corpus["meta"]["urls_extracted"] += len(to_extract)
            corpus["meta"]["credits_estimate"] += EXTRACT_CREDITS_PER_URL * len(to_extract)
            for item in extracted.get("results") or []:
                page = pages.get(item.get("url") or "")
                if page is not None:
                    page["raw_content"] = normalise(item.get("raw_content") or "")
                    page["title"] = item.get("title") or page["title"]

        kept = []
        for page in ordered:
            content = page["raw_content"] or page["search_content"]
            if len(content) < 200:
                continue
            page["content_source"] = "extract" if page["raw_content"] else "search"
            page["chars"] = len(content)
            kept.append(page)
        corpus["kinds"][kind] = {"searches": searches, "pages": kept}

    urls = [p["url"] for k in corpus["kinds"].values() for p in k["pages"]]
    corpus["meta"]["pages"] = len(urls)
    corpus["meta"]["unique_urls"] = len(set(urls))
    corpus["meta"]["new_vs_firecrawl"] = len({u for u in urls if u not in firecrawl_urls})
    corpus["meta"]["firecrawl_pages"] = len(firecrawl_urls)
    corpus["meta"]["credits_estimate"] = round(corpus["meta"]["credits_estimate"], 2)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(corpus, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: corpus["meta"][k] for k in ("search_calls", "extract_calls", "urls_extracted", "pages", "unique_urls", "new_vs_firecrawl", "credits_estimate")}, indent=2))
    for kind, block in corpus["kinds"].items():
        print(f"{kind}: {len(block['pages'])} pages")
        for page in block["pages"][:3]:
            print(f"  {page['url']} ({page['chars']} chars, {page['content_source']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
