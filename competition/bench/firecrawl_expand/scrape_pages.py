#!/usr/bin/env python3
"""Scrape the expanded provider-docs corpus with Firecrawl v2."""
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
import os as _os
ROOT = Path(_os.environ.get("FIRECRAWL_EXPAND_ROOT", "/tmp/firecrawl-expand"))
RAW = ROOT / "raw"
OLD = json.loads((ROOT / "src" / "old-corpus.json").read_text())

PAGES = [
    # AWS access key ID
    {"kind": "AWS access key ID", "slug": "aws-update", "priority": 0,
     "url": "https://docs.aws.amazon.com/IAM/latest/UserGuide/id-credentials-access-keys-update.html"},
    {"kind": "AWS access key ID", "slug": "aws-manage", "priority": 1,
     "url": "https://docs.aws.amazon.com/IAM/latest/UserGuide/id_credentials_access-keys.html"},
    {"kind": "AWS access key ID", "slug": "aws-admin-managed", "priority": 2,
     "url": "https://docs.aws.amazon.com/IAM/latest/UserGuide/access-keys-admin-managed.html"},
    # GitHub personal access token
    {"kind": "GitHub personal access token", "slug": "gh-pat-manage", "priority": 0,
     "url": "https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens"},
    {"kind": "GitHub personal access token", "slug": "gh-pat-expiry", "priority": 1,
     "url": "https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/token-expiration-and-revocation"},
    {"kind": "GitHub personal access token", "slug": "gh-pat-org-revoke", "priority": 2,
     "url": "https://docs.github.com/en/organizations/managing-programmatic-access-to-your-organization/reviewing-and-revoking-personal-access-tokens-in-your-organization"},
    # Stripe secret key
    {"kind": "Stripe secret key", "slug": "stripe-keys", "priority": 0,
     "url": "https://docs.stripe.com/keys"},
    {"kind": "Stripe secret key", "slug": "stripe-best-practices", "priority": 1,
     "url": "https://docs.stripe.com/keys-best-practices"},
    # Slack bot token
    {"kind": "Slack bot token", "slug": "slack-rotation", "priority": 0,
     "url": "https://docs.slack.dev/authentication/using-token-rotation"},
    {"kind": "Slack bot token", "slug": "slack-auth-revoke", "priority": 1,
     "url": "https://docs.slack.dev/reference/methods/auth.revoke"},
    # Database password
    {"kind": "database password", "slug": "postgres-alterrole", "priority": 0,
     "url": "https://www.postgresql.org/docs/current/sql-alterrole.html"},
    {"kind": "database password", "slug": "mysql-alter-user", "priority": 1,
     "url": "https://dev.mysql.com/doc/refman/8.4/en/alter-user.html"},
    {"kind": "database password", "slug": "mysql-password-management", "priority": 2,
     "url": "https://dev.mysql.com/doc/refman/8.4/en/password-management.html"},
    # Private key
    {"kind": "private key", "slug": "pk-github-generate", "priority": 0,
     "url": "https://docs.github.com/en/authentication/connecting-to-github-with-ssh/generating-a-new-ssh-key-and-adding-it-to-the-ssh-agent"},
    {"kind": "private key", "slug": "pk-github-review", "priority": 1,
     "url": "https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/reviewing-your-ssh-keys"},
    {"kind": "private key", "slug": "pk-openssh-man", "priority": 2,
     "url": "https://man.openbsd.org/ssh-keygen.1"},
    {"kind": "private key", "slug": "pk-aws-transfer", "priority": 3,
     "url": "https://docs.aws.amazon.com/transfer/latest/userguide/keyrotation.html"},
    {"kind": "private key", "slug": "pk-google-iam", "priority": 4,
     "url": "https://docs.cloud.google.com/iam/docs/key-rotation"},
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
    except Exception as exc:  # noqa: BLE001
        print(f"credit lookup failed: {exc}", file=sys.stderr)
        return None


def scrape(key: str, url: str) -> dict:
    res = api("POST", "/scrape", key, {
        "url": url,
        "formats": ["markdown"],
        "onlyMainContent": True,
        "maxAge": 0,
        "timeout": 180000,
    })
    data = res.get("data") or {}
    md = data.get("markdown") or ""
    meta = data.get("metadata") or {}
    return {
        "url": url,
        "final_url": meta.get("url") or meta.get("sourceURL") or url,
        "title": meta.get("title") or "",
        "status_code": meta.get("statusCode"),
        "markdown": md,
        "markdown_chars": len(md),
        "success": bool(res.get("success")) and len(md) > 500,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    key = os.environ.get("FIRECRAWL_API_KEY", "").strip().strip('"')
    if not key:
        print("FIRECRAWL_API_KEY is not set", file=sys.stderr)
        return 2
    RAW.mkdir(parents=True, exist_ok=True)
    before = credits(key)
    old_by_url = {p["url"]: p for p in OLD.get("pages", [])}
    records = []
    for i, spec in enumerate(PAGES, 1):
        rec = dict(spec)
        raw_path = RAW / f"{spec['slug']}.json"
        try:
            page = scrape(key, spec["url"])
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED {spec['slug']}: {exc}", file=sys.stderr)
            page = None
        if page and page["success"]:
            rec.update(page)
            rec["source"] = "scraped"
        elif spec["url"] in old_by_url:
            old = old_by_url[spec["url"]]
            rec.update({
                "url": old["url"], "final_url": old.get("final_url", old["url"]),
                "title": old.get("title", ""), "status_code": old.get("status_code"),
                "markdown": old.get("markdown", ""), "markdown_chars": old.get("markdown_chars", 0),
                "success": True, "retrieved_at": old.get("scraped_at") or old.get("retrieved_at", ""),
                "source": "old-corpus-fallback", "error": str(exc) if page is None else "scrape-failed",
            })
        else:
            rec.update({"success": False, "markdown": "", "markdown_chars": 0,
                        "error": str(exc) if page is None else "scrape-failed"})
        (RAW / f"{spec['slug']}.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False))
        records.append(rec)
        low = rec.get("markdown", "").lower()
        hits = [w for w in ("rotat", "revok", "deactivat", "delet", "regenerat", "change", "password", "compromis") if w in low]
        print(f"[{i:2d}/{len(PAGES)}] {spec['kind']:28s} {spec['slug']:24s} ok={rec.get('success')} "
              f"chars={rec.get('markdown_chars',0):6d} hits={','.join(hits)} title={rec.get('title','')[:60]}")
        time.sleep(3)
    after = credits(key)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "credits_before": before,
        "credits_after": after,
        "credits_this_run": (before["remainingCredits"] - after["remainingCredits"]) if before and after else None,
        "scrape_attempts": len(PAGES),
        "scrapes_ok": sum(1 for r in records if r.get("success")),
        "records": [{k: v for k, v in r.items() if k != "markdown"} for r in records],
    }
    (ROOT / "scrape-summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: summary[k] for k in ("scrape_attempts", "scrapes_ok", "credits_before", "credits_after", "credits_this_run")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
