#!/usr/bin/env python3
"""Run Firecrawl web searches to find official credential rotation/revocation pages."""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "https://api.firecrawl.dev/v2"
OUT = Path("/tmp/firecrawl-expand/search")

SEARCHES = [
    ("aws-access-key", "AWS IAM rotate access key deactivate delete access keys official documentation"),
    ("github-pat", "GitHub revoke personal access token rotate token official documentation"),
    ("stripe-key", "Stripe rotate API secret key rolling keys official documentation"),
    ("slack-token", "Slack revoke access token auth.revoke token rotation official developer documentation"),
    ("database-password", "PostgreSQL change role password ALTER ROLE official documentation"),
    ("mysql-password", "MySQL ALTER USER change password password management official documentation"),
    ("private-key-github", "GitHub SSH key compromised delete rotate SSH keys official documentation"),
    ("private-key-ca", "CA/Browser Forum private key compromise revocation subscriber key official requirements"),
]


def api(method: str, path: str, key: str, payload: dict | None = None, timeout: int = 120, retries: int = 3) -> dict:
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


def main() -> int:
    key = os.environ.get("FIRECRAWL_API_KEY", "").strip().strip('"')
    if not key:
        print("FIRECRAWL_API_KEY is not set", file=sys.stderr)
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    all_records = []
    for purpose, query in SEARCHES:
        record = {"purpose": purpose, "query": query, "limit": 8, "ran_at": datetime.now(timezone.utc).isoformat()}
        try:
            res = api("POST", "/search", key, {"query": query, "limit": 8, "sources": ["web"]})
            data = res.get("data") or {}
            web = data.get("web") if isinstance(data, dict) else data
            web = web or []
            record["results"] = [
                {"title": item.get("title"), "url": item.get("url"), "description": item.get("description")}
                for item in web[:8]
            ]
            record["credits_used"] = res.get("creditsUsed") or (data.get("creditsUsed") if isinstance(data, dict) else None)
            record["ok"] = True
        except Exception as exc:  # noqa: BLE001
            record["ok"] = False
            record["error"] = str(exc)
            record["results"] = []
        all_records.append(record)
        print(f"\n=== {purpose}: {query} (ok={record['ok']}, credits={record.get('credits_used')})")
        for r in record["results"]:
            print(f"  {r['url']}\n    {r['title']}")
        time.sleep(2)
    (OUT / "searches.json").write_text(json.dumps(all_records, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
