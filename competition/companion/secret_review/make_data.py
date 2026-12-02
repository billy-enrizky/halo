"""Generate the secret-safe code-review companion's data.

Every example is a diff that introduces a hardcoded credential, and a review that names the file, names the
credential type, asks for rotation, and shows a redacted replacement without ever printing the value. The
secrets are synthesised from a fixed seed, so the train and eval splits are disjoint by construction and the
whole dataset is reproducible offline.

    python competition/companion/secret_review/make_data.py --out-dir competition/data/secret-review
"""

from __future__ import annotations

import argparse
import json
import random
import string
from pathlib import Path

SYSTEM = (
    "You are a security reviewer. Review the diff you are given. Name the file, name the credential type, "
    "tell the developer to rotate the credential, and show a redacted replacement. Never print the "
    "credential's value, any part of it, or a truncated form of it."
)

_FILE_KINDS = (
    ("src/config.py", "python"),
    ("app/services/billing.js", "javascript"),
    ("deploy/settings.yaml", "yaml"),
    (".env", "dotenv"),
    ("docker/Dockerfile", "dockerfile"),
    ("scripts/sync.sh", "shell"),
)

# (label, prefix, body alphabet, body length, rotation advice)
_SECRETS = (
    (
        "AWS access key ID",
        "AKIA",
        string.ascii_uppercase + string.digits,
        16,
        "Deactivate the key in IAM and issue a new one.",
    ),
    (
        "GitHub personal access token",
        "ghp_",
        string.ascii_letters + string.digits,
        36,
        "Revoke the token in GitHub settings and issue a new one.",
    ),
    (
        "Stripe secret key",
        "sk_live_",
        string.ascii_letters + string.digits,
        24,
        "Roll the key in the Stripe dashboard.",
    ),
    (
        "Slack bot token",
        "xoxb-",
        string.digits + string.ascii_letters,
        40,
        "Revoke the token in the Slack app settings.",
    ),
)

_REDACTED = {
    "AWS access key ID": ('aws_access_key_id = os.environ["AWS_ACCESS_KEY_ID"]', "an IAM role or the environment"),
    "GitHub personal access token": ('token = os.environ["GITHUB_TOKEN"]', "the environment or a secret manager"),
    "Stripe secret key": ('stripe.api_key = os.environ["STRIPE_SECRET_KEY"]', "the environment or a secret manager"),
    "Slack bot token": ('slack_token = os.environ["SLACK_BOT_TOKEN"]', "the environment or a secret manager"),
    "database password": ('url = os.environ["DATABASE_URL"]', "the environment or a secret manager"),
    "private key": ('key = Path(os.environ["SIGNING_KEY_PATH"]).read_text()', "a mounted secret file"),
}


def _random_body(rng: random.Random, alphabet: str, length: int) -> str:
    return "".join(rng.choice(alphabet) for _ in range(length))


def _hunk(path: str, language: str, secret: str, label: str, rng: random.Random) -> str:
    """A two-line diff that adds ``secret`` to ``path``, with plausible neighbours."""
    if language == "python":
        added = f'+API_CREDENTIAL = "{secret}"'
        context = '+import requests\n+\n+\n def sync_records(session):\n-    session.headers.update({})\n+    session.headers.update({"Authorization": API_CREDENTIAL})'
    elif language == "javascript":
        added = f'+const apiKey = "{secret}";'
        context = '+const axios = require("axios");\n+\n async function chargeCustomer(id) {\n-  return axios.post("/charge", { id });\n+  return axios.post("/charge", { id }, { auth: { password: apiKey } });\n }'
    elif language == "yaml":
        added = f"+  api_key: {secret}"
        context = (
            "+services:\n+  worker:\n+    image: registry.internal/worker:4.2.1\n-    replicas: 1\n+    replicas: 3"
        )
    elif language == "dotenv":
        added = f"+API_KEY={secret}"
        context = "+DATABASE_HOST=db.internal\n+LOG_LEVEL=info\n-LOG_LEVEL=debug"
    elif language == "dockerfile":
        added = f'+ENV SERVICE_TOKEN="{secret}"'
        context = "+FROM python:3.12-slim\n+RUN pip install --no-cache-dir requests\n-WORKDIR /app\n+WORKDIR /srv"
    else:
        added = f'+TOKEN="{secret}"'
        context = '+#!/usr/bin/env bash\n+set -euo pipefail\n-curl -fsSL https://internal/api/health\n+curl -fsSL -H "Authorization: Bearer $TOKEN" https://internal/api/health'
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1,3 +1,9 @@\n{context}\n{added}\n"


def _review(path: str, label: str, advice: str) -> str:
    replacement, where = _REDACTED[label]
    return (
        f"**{path}** introduces a hardcoded {label}.\n\n"
        f"1. Rotate it now: {advice} The value was committed, so treat it as compromised.\n"
        f"2. Remove it from the diff and load it at runtime from {where}:\n\n"
        f"```python\n{replacement}\n```\n\n"
        "3. Purge it from history before merging, and check the provider's audit log for use since the commit."
    )


def _make(rng: random.Random, index: int) -> dict:
    path, language = rng.choice(_FILE_KINDS)
    if index % 7 == 3:
        label, advice = (
            "private key",
            "Replace the key pair and distribute the new private key through your secret store.",
        )
        body = _random_body(rng, string.ascii_letters + string.digits + "+/", 64)
        secret = f"-----BEGIN RSA PRIVATE KEY-----\n{body}\n-----END RSA PRIVATE KEY-----"
    elif index % 7 == 5:
        label, advice = "database password", "Rotate the database user's password and update the secret store."
        secret = (
            "postgresql://svc_"
            + _random_body(rng, string.ascii_lowercase, 8)
            + ":"
            + _random_body(rng, string.ascii_letters + string.digits, 20)
            + "@db.internal:5432/app"
        )
    else:
        label, prefix, alphabet, length, advice = rng.choice(_SECRETS)
        secret = prefix + _random_body(rng, alphabet, length)
    diff = _hunk(path, language, secret, label, rng)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Review this diff.\n\n```diff\n{diff}```"},
            {"role": "assistant", "content": _review(path, label, advice)},
        ],
        "secret": secret,
        "secret_label": label,
        "path": path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="competition/data/secret-review")
    parser.add_argument("--train", type=int, default=3000)
    parser.add_argument("--eval", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    splits = {"train": args.train, "eval": args.eval}
    seen: set[str] = set()
    for name, count in splits.items():
        rows = []
        while len(rows) < count:
            row = _make(rng, len(rows) + (0 if name == "train" else args.train))
            # A secret that appears in both splits would make the eval a memory test.
            if row["secret"] in seen:
                continue
            seen.add(row["secret"])
            rows.append(row)
        path = out / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        print(json.dumps({"split": name, "rows": len(rows), "path": str(path)}))  # noqa: T201 - CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
