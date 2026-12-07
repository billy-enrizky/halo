#!/usr/bin/env python3
from __future__ import annotations
import json, os, sys, time, urllib.error, urllib.request
from datetime import datetime, timezone
from pathlib import Path
API = "https://api.firecrawl.dev/v2"
OUT = Path("/tmp/firecrawl-expand/search")
SEARCHES = [
    ("slack-auth-revoke", "site:docs.slack.dev auth.revoke method revoke access token"),
    ("slack-token-rotation", "site:docs.slack.dev using token rotation refresh token"),
    ("private-key-rotation", "site:cloud.google.com rotate SSH keys remove SSH keys official"),
    ("private-key-aws", "site:docs.aws.amazon.com rotate SSH key pair EC2 official"),
    ("cabforum-private-key", "site:cabforum.org private key compromise revocation"),
]
def api(method, path, key, payload=None, timeout=120, retries=3):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(API + path, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, method=method)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:800]
            if exc.code == 429 and attempt < retries - 1:
                time.sleep(30 * (attempt + 1)); continue
            raise RuntimeError(f"{method} {path} -> HTTP {exc.code}: {detail}") from exc
    raise RuntimeError("retries exhausted")
def main():
    key = os.environ["FIRECRAWL_API_KEY"].strip().strip('"')
    out = []
    for purpose, query in SEARCHES:
        rec = {"purpose": purpose, "query": query, "limit": 6, "ran_at": datetime.now(timezone.utc).isoformat()}
        try:
            res = api("POST", "/search", key, {"query": query, "limit": 6, "sources": ["web"]})
            data = res.get("data") or {}
            web = data.get("web") if isinstance(data, dict) else data
            rec["results"] = [{"title": i.get("title"), "url": i.get("url"), "description": i.get("description")} for i in (web or [])[:6]]
            rec["credits_used"] = res.get("creditsUsed") or (data.get("creditsUsed") if isinstance(data, dict) else None)
            rec["ok"] = True
        except Exception as exc:
            rec.update(ok=False, error=str(exc), results=[])
        out.append(rec)
        print(f"\n=== {purpose} (ok={rec['ok']}, credits={rec.get('credits_used')})")
        for r in rec["results"]:
            print(f"  {r['url']}\n    {r['title']}")
        time.sleep(2)
    (OUT / "searches-targeted.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
main()
