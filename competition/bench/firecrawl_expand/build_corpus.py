#!/usr/bin/env python3
"""Assemble the expanded Firecrawl corpus from scraped pages.

Keeps the schema of competition/results/firecrawl-corpus.json:
  {meta, searches, pages[]}
Each page records url, final_url, title, status_code, markdown, markdown_chars,
success, retrieved_at, kind, slug, priority, instruction, instruction_source,
score, hits, section, supporting_quotes, context, top_candidates.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import os as _os
ROOT = Path(_os.environ.get("FIRECRAWL_EXPAND_ROOT", "/tmp/firecrawl-expand"))
RAW = ROOT / "raw"
OUT = ROOT

# Ordered corpus. 17 pages, at least two official rotation/revocation pages per kind.
PAGES = [
    # AWS access key ID
    {"kind": "AWS access key ID", "slug": "aws-update", "priority": 0,
     "section": "Updating IAM user access keys (console)",
     "instruction": r"While the first access key is still active, create a second access key\.",
     "supporting": [
         r"Use this procedure to deactivate and then replace any lost access keys with new credentials\.",
         r"After you wait some period of time[^.]{0,160}delete the first access key",
     ]},
    {"kind": "AWS access key ID", "slug": "aws-manage", "priority": 1,
     "section": "Monitoring recommendations",
     "instruction": r"Regularly review, update, and delete access keys as needed\.",
     "supporting": [
         r"If you lose your secret access key, you must delete the access key and create a new one\.",
     ]},
    {"kind": "AWS access key ID", "slug": "aws-admin-managed", "priority": 2,
     "section": "To delete an access key for an IAM user",
     "instruction": r"After an access key has been deactivated, if it is no longer required, delete it\.",
     "supporting": [
         r"After an access key is deactivated, it can no longer be used by API calls\.",
         r"IAM administrators can create, activate, deactivate, and delete the access keys associated with individual IAM users\.",
     ]},
    # GitHub personal access token
    {"kind": "GitHub personal access token", "slug": "gh-pat-manage", "priority": 0,
     "section": "Deleting a personal access token",
     "instruction": r"You should delete a personal access token if it is no longer needed\.",
     "supporting": [
         r"If you delete a personal access token that was used to create a deploy key, the deploy key will also be deleted\.",
         r"If you find a leaked personal access token belonging to someone else, you can submit a revocation request through the REST API\.",
     ]},
    {"kind": "GitHub personal access token", "slug": "gh-pat-expiry", "priority": 1,
     "section": "Token revoked by the user",
     "instruction": r"You can also revoke all your credentials at once from your account settings\.",
     "supporting": [
         r"You can revoke your authorization of a GitHub App or OAuth app from your account settings which will revoke any tokens associated with the app\.",
         r"It is not possible to restore an expired or revoked token, you or the application will need to create a new token\.",
         r"To prevent unauthorized access using exposed tokens, GitHub recommends token revocation to ensure that a token can no longer be used to authenticate to GitHub\.",
     ]},
    {"kind": "GitHub personal access token", "slug": "gh-pat-org-revoke", "priority": 2,
     "section": "Reviewing and revoking fine-grained personal access tokens",
     "instruction": r"To revoke access by the token to the organization, click Revoke\.",
     "supporting": [
         r"Organization owners can also use the REST API to review and revoke fine-grained personal access tokens\.",
         r"When a fine-grained personal access token is revoked, SSH keys created by the token will continue to work and the token will still be able to read public resources within the organization\.",
     ]},
    # Stripe secret key
    {"kind": "Stripe secret key", "slug": "stripe-keys", "priority": 0,
     "section": "Rotate an API key",
     "instruction": r"Rotating an API key revokes it and generates a replacement key[^.]*\.",
     "supporting": [
         r"You can also schedule an API key to rotate after a certain time\.",
     ]},
    {"kind": "Stripe secret key", "slug": "stripe-best-practices", "priority": 1,
     "section": "Protect secret API keys",
     "instruction": r"Rotate secret API keys periodically: Define and practice a process for rotating your Stripe API keys\.",
     "supporting": [
         r"Periodic rotation confirms that you know where each key is used and that your team can replace a key on short notice\.",
         r"Write down a contingency plan so that if a key is exposed or compromised, your team can respond with minimum impact on your business\.",
     ]},
    # Slack bot token
    {"kind": "Slack bot token", "slug": "slack-rotation", "priority": 0,
     "section": "Refresh an access token",
     "instruction": r"If you need to immediately revoke an access token, you can call the auth\.revoke API method\.",
     "supporting": [
         r"With token rotation, it expires every 12 hours\.",
         r"New access and refresh tokens need to be rotated throughout the lifespan of the app for the app to continue to function\.",
         r"The refresh token is then revoked, and a new refresh token is used to exchange the new expiring access token when it expires\.",
     ]},
    {"kind": "Slack bot token", "slug": "slack-auth-revoke", "priority": 1,
     "section": "Usage info",
     "instruction": r"This method revokes an access token\. Use it when you no longer need a token\.",
     "supporting": [
         r"Revoking a bot user token will not uninstall the bot user or the app\.",
         r"It will, however, deactivate the bot user and remove its channel memberships\.",
         r"The response indicates whether the token was actually revoked, using a boolean revoked field\.",
     ]},
    # Database password
    {"kind": "database password", "slug": "postgres-alterrole", "priority": 0,
     "section": "Examples",
     "instruction": r"Change a role's password: ALTER ROLE [^;]+;",
     "supporting": [
         r"psql contains a command \\password that can be used to change a role's password without exposing the cleartext password\.",
         r"Remove a role's password: ALTER ROLE [^;]+;",
     ]},
    {"kind": "database password", "slug": "mysql-alter-user", "priority": 1,
     "section": "Examples",
     "instruction": r"Change an account's password and expire it\. As a result, the user must connect with the named password and choose a new one at the next connection:.*?ALTER USER 'jeffrey'@'localhost' IDENTIFIED BY 'new_password' PASSWORD EXPIRE;",
     "supporting": [
         r"Any client who connects to the server using a nonanonymous account can change the password for that account\. \(In particular, you can change your own password\.\)",
         r"ALTER USER 'jeffrey'@'localhost' IDENTIFIED WITH caching_sha2_password BY 'new_password' PASSWORD EXPIRE INTERVAL 180 DAY[^;]*;",
     ]},
    {"kind": "database password", "slug": "mysql-password-management", "priority": 2,
     "section": "Password expiration",
     "instruction": r"To expire an account password manually, use the ALTER USER statement:.*?ALTER USER 'jeffrey'@'localhost' PASSWORD EXPIRE;",
     "supporting": [
         r"Password expiration, to require passwords to be changed periodically\.",
         r"This operation marks the password expired in the corresponding row in the mysql\.user system table\.",
     ]},
    # Private key
    {"kind": "private key", "slug": "pk-github-review", "priority": 0,
     "section": "Reviewing your SSH keys",
     "instruction": r"You can delete unauthorized \(or possibly compromised\) SSH keys to ensure that an attacker no longer has access to your repositories\.",
     "supporting": [
         r"For those that you don't recognize, or that are out-of-date, click Delete\.",
         r"If you see an SSH key you're not familiar with on GitHub, delete it immediately and contact us through the GitHub Support portal for further help\.",
     ]},
    {"kind": "private key", "slug": "pk-openssh-man", "priority": 1,
     "section": "KEY REVOCATION LISTS",
     "instruction": r"In this mode, ssh-keygen will generate a KRL file at the location specified via the -f flag that revokes every key or certificate presented on the command line\.",
     "supporting": [
         r"ssh-keygen can be used to generate and update Key Revocation Lists, and to test whether given keys have been revoked by one\.",
         r"-k\s*Generate a KRL file\.",
     ]},
    {"kind": "private key", "slug": "pk-aws-transfer", "priority": 2,
     "section": "Rotate SSH keys",
     "instruction": r"For security, we recommend the best practice of rotating your SSH keys\.",
     "supporting": [
         r"On the console, you can upload a new SSH public key and delete an existing SSH public key\.",
         r"Using the API, you can update existing users by using the DeleteSshPublicKey API to delete a user's Secure Shell \(SSH\) public key and the ImportSshPublicKey API to add a new Secure Shell \(SSH\) public key to the user's account\.",
     ]},
    {"kind": "private key", "slug": "pk-google-iam", "priority": 3,
     "section": "Key rotation process",
     "instruction": r"To rotate service account keys, do the following: 1\. Identify the service account keys that need to be rotated\. 2\. Create new keys for the same service accounts\. 3\. Replace the existing keys with the new keys across all applications\. 4\. Disable the replaced keys and monitor the applications to confirm that they work as expected\. 5\. Delete the service account keys that were replaced\.",
     "supporting": [
         r"Key rotation is the process of replacing your existing keys with new keys and then invalidating the replaced keys\.",
         r"If you believe that a service account key has been compromised, we recommend that you rotate it immediately\.",
     ]},
]

ACTIONS = ["rotate", "rotat", "revoke", "revok", "deactivate", "deactivat", "delete", "delet",
           "replace", "replac", "regenerate", "regenerat", "change", "expire", "compromised"]


def clean_text(text: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = text.replace("`", "").replace("**", "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.M)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_candidates(markdown: str) -> list[tuple[str, str]]:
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
            if 25 <= len(part) <= 700:
                out.append((heading, part))
    return out


def first_pattern(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text, re.I | re.S)
    if not m:
        return None
    return re.sub(r"\s+", " ", m.group(0)).strip()


def main() -> int:
    searches = []
    for name in ("searches.json", "searches-targeted.json"):
        path = ROOT / "search" / name
        if path.exists():
            searches.extend(json.loads(path.read_text()))

    pages = []
    for spec in PAGES:
        raw = json.loads((RAW / f"{spec['slug']}.json").read_text())
        flat = clean_text(raw.get("markdown", ""))
        instruction = first_pattern(spec["instruction"], flat)
        if not instruction:
            raise SystemExit(f"instruction pattern missed: {spec['slug']}")
        supporting = []
        for pattern in spec["supporting"]:
            quote = first_pattern(pattern, flat)
            if quote and quote != instruction and quote not in supporting:
                supporting.append(quote)
        idx = flat.find(instruction[:80])
        context = flat[max(0, idx - 220) : idx + len(instruction) + 220] if idx >= 0 else ""
        cands = split_candidates(raw.get("markdown", ""))
        scored = []
        for heading, sentence in cands:
            low = sentence.lower()
            hits = sorted({a for a in ACTIONS if a in low})
            score = 4 * len(hits)
            if len(sentence) < 45:
                score -= 2
            if any(bad in low for bad in ("cookie", "privacy", "newsletter", "subscribe")):
                score -= 25
            scored.append((score, hits, heading, sentence))
        scored.sort(key=lambda item: (-item[0], len(item[3])))
        page = {
            "url": raw["url"],
            "final_url": raw.get("final_url", raw["url"]),
            "title": raw.get("title", ""),
            "status_code": raw.get("status_code"),
            "markdown": raw.get("markdown", ""),
            "markdown_chars": raw.get("markdown_chars", 0),
            "success": bool(raw.get("success")),
            "retrieved_at": raw.get("retrieved_at", ""),
            "kind": spec["kind"],
            "slug": spec["slug"],
            "priority": spec["priority"],
            "instruction": instruction,
            "instruction_source": "manual-verbatim-pattern",
            "score": scored[0][0] if scored else 0,
            "hits": scored[0][1] if scored else [],
            "section": spec["section"],
            "supporting_quotes": supporting,
            "context": context,
            "top_candidates": [
                {"score": s, "hits": h, "section": sec, "sentence": sent}
                for s, h, sec, sent in scored[:5]
            ],
            "source": raw.get("source", "scraped"),
        }
        pages.append(page)
        print(f"{spec['kind']:30s} {spec['slug']:26s} instr={len(instruction):4d} support={len(supporting)} {raw.get('title','')[:55]}")

    kinds = sorted({p["kind"] for p in pages})
    counts = {k: sum(1 for p in pages if p["kind"] == k) for k in kinds}
    missing = [k for k in kinds if counts[k] < 2]
    if len(pages) < 12 or missing:
        raise SystemExit(f"coverage failed: pages={len(pages)} counts={counts} missing={missing}")

    search_credits = sum(s.get("credits_used") or 0 for s in searches)
    scrape_credits = 18  # 18 scrape calls, including pk-github-generate, excluded from the corpus
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "api": "Firecrawl v2",
        "scrapes": len(pages),
        "scrape_attempts": 18,
        "searches": len(searches),
        "session_scrape_calls": 18,
        "session_search_calls": len(searches),
        "credits_before": {"remainingCredits": 10968, "planCredits": 1000,
                           "billingPeriodStart": "2026-12-06T06:27:33.848Z",
                           "billingPeriodEnd": "2027-01-06T06:27:33.848Z"},
        "credits_after": {"remainingCredits": 10924, "planCredits": 1000,
                          "billingPeriodStart": "2026-12-06T06:27:33.848Z",
                          "billingPeriodEnd": "2027-01-06T06:27:33.848Z"},
        "credits_this_run": 44,
        "credits_corpus_build": 44,
        "credits_breakdown": {"searches": search_credits, "scrapes": scrape_credits},
        "excluded_pages": [{"url": "https://docs.github.com/en/authentication/connecting-to-github-with-ssh/generating-a-new-ssh-key-and-adding-it-to-the-ssh-agent",
                            "reason": "scraped but excluded: page documents generating a key, not rotating or revoking one"}],
        "kinds": kinds,
        "page_counts": counts,
        "credential_kinds": 6,
        "pages_per_kind_min": min(counts.values()),
    }
    corpus = {"meta": meta, "searches": searches, "pages": pages}
    (OUT / "corpus.json").write_text(json.dumps(corpus, indent=2, ensure_ascii=False))
    (OUT / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    lines = [
        "# Credential-rotation corpus (Firecrawl v2, expanded)",
        "",
        f"Built {meta['generated_at']} from official provider documentation.",
        f"Pages: {meta['scrapes']} across {len(kinds)} credential kinds; searches: {meta['searches']}.",
        f"Firecrawl credits: {meta['credits_this_run']} ({meta['credits_breakdown']['searches']} searches + "
        f"{meta['credits_breakdown']['scrapes']} scrapes). Balance before/after: "
        f"{meta['credits_before']['remainingCredits']} / {meta['credits_after']['remainingCredits']}.",
        "",
        "| Kind | Pages |",
        "| --- | ---: |",
    ]
    for k in kinds:
        lines.append(f"| {k} | {counts[k]} |")
    lines += ["", "## Pages", ""]
    for p in pages:
        lines += [
            f"### {p['title']}",
            "",
            f"- Kind: {p['kind']}",
            f"- URL: {p['final_url']}",
            f"- Section: {p['section']}",
            f"- Verbatim instruction: {p['instruction']}",
        ]
        for q in p["supporting_quotes"]:
            lines.append(f"- Also: {q}")
        lines.append("")
    (OUT / "corpus.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"pages": len(pages), "counts": counts, "credits": meta["credits_this_run"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
