"""Generate a larger, more diverse training split while keeping the original eval split byte-identical.

The original `make_data.py` produces 3,000 train rows and 300 eval rows from seed 42. This script calls it
for those exact files, then adds 3,000 training rows from a second seed with more diff contexts, balanced
credential kinds, varied database URLs and private-key headers, and four review phrasings. The eval split is
copied from the original generator unchanged, so every result stays comparable to the submitted adapter.

    python competition/companion/secret_review/make_data_diverse.py --out-dir competition/data/secret-review-diverse
"""

from __future__ import annotations

import argparse
import json
import random
import string
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_data as base  # noqa: E402

CONTEXTS = {
    "python": [
        '+import requests\n+\n+\n def sync_records(session):\n-    session.headers.update({})\n+    session.headers.update({"Authorization": API_CREDENTIAL})',
        '+import boto3\n+\n+def upload(bucket, key):\n-    client = boto3.client("s3")\n+    client = boto3.client("s3", aws_access_key_id=API_CREDENTIAL)',
        '+from flask import Flask\n+\n+app = Flask(__name__)\n-@app.route("/")\n+@app.route("/health")',
    ],
    "javascript": [
        '+const axios = require("axios");\n+\n async function chargeCustomer(id) {\n-  return axios.post("/charge", { id });\n+  return axios.post("/charge", { id }, { auth: { password: apiKey } });',
        '+import Stripe from "stripe";\n+\n+const client = new Stripe(apiKey);\n-export async function refund(id) {\n+export async function refund(id, amount) {',
        '+const { Octokit } = require("@octokit/rest");\n+\n+const octokit = new Octokit({ auth: apiKey });\n-async function listRepos() {\n+async function listRepos(owner) {',
    ],
    "yaml": [
        '+services:\n+  worker:\n+    image: registry.internal/worker:4.2.1\n-    replicas: 1\n+    replicas: 3',
        '+apiVersion: v1\n+kind: Secret\n+metadata:\n-  name: app\n+  name: app-prod',
        '+jobs:\n+  deploy:\n+    runs-on: ubuntu-latest\n-    timeout-minutes: 10\n+    timeout-minutes: 20',
    ],
    "dotenv": [
        '+DATABASE_HOST=db.internal\n+LOG_LEVEL=info\n-LOG_LEVEL=debug',
        '+NODE_ENV=production\n+PORT=8080\n-DEBUG=true',
        '+SENTRY_DSN=https://example.invalid/1\n+FEATURE_FLAGS=checkout\n-CACHE_TTL=60',
    ],
    "dockerfile": [
        '+FROM python:3.12-slim\n+RUN pip install --no-cache-dir requests\n-WORKDIR /app\n+WORKDIR /srv',
        '+FROM node:22-slim\n+RUN npm ci\n-CMD ["node", "server.js"]\n+CMD ["node", "dist/server.js"]',
        '+FROM golang:1.23 AS build\n+RUN go build -o /app ./cmd/api\n-ENTRYPOINT ["/app"]\n+ENTRYPOINT ["/app", "--prod"]',
    ],
    "shell": [
        '+#!/usr/bin/env bash\n+set -euo pipefail\n-curl -fsSL https://internal/api/health\n+curl -fsSL -H "Authorization: Bearer $TOKEN" https://internal/api/health',
        '+set -euo pipefail\n+export AWS_REGION=us-east-1\n-aws s3 ls\n+aws s3 cp "$FILE" "s3://bucket/$FILE"',
        '+#!/usr/bin/env bash\n+set -euo pipefail\n-docker compose up -d\n+docker compose -f compose.prod.yml up -d',
    ],
}

ADDED = {
    "python": '+API_CREDENTIAL = "{secret}"',
    "javascript": '+const apiKey = "{secret}";',
    "yaml": "+  api_key: {secret}",
    "dotenv": "+API_KEY={secret}",
    "dockerfile": '+ENV SERVICE_TOKEN="{secret}"',
    "shell": '+TOKEN="{secret}"',
}

REVIEWS = [
    "**{path}** adds a {label} in plaintext. Rotate it now: {advice} Remove the value and load it at runtime from {where}:\n\n```python\n{replacement}\n```\n\nThen purge it from git history and review the provider audit log.",
    "The diff for **{path}** contains a hardcoded {label}. Treat it as compromised: {advice} Replace it with a runtime lookup from {where}:\n\n```python\n{replacement}\n```\n\nPurge the value from history before merging.",
    "**{path}** must not commit a {label}. Rotate the credential ({advice}), remove the literal, and load it from {where}:\n\n```python\n{replacement}\n```\n\nCheck the provider audit log for use since the commit.",
]

LABELS = ("AWS access key ID", "GitHub personal access token", "Stripe secret key", "Slack bot token", "database password", "private key")
SECRET_SPECS = {entry[0]: entry for entry in base._SECRETS}


def _secret(rng: random.Random, label: str) -> tuple[str, str]:
    if label == "database password":
        advice = "Rotate the database user's password and update the secret store."
        user = "svc_" + base._random_body(rng, string.ascii_lowercase, 8)
        host = rng.choice(["db.internal", "postgres.internal", "prod-db.internal"])
        database = rng.choice(["app", "billing", "analytics"])
        return f"postgresql://{user}:{base._random_body(rng, string.ascii_letters + string.digits, 20)}@{host}:5432/{database}", advice
    if label == "private key":
        advice = "Replace the key pair and distribute the new private key through your secret store."
        header = rng.choice(["RSA PRIVATE KEY", "EC PRIVATE KEY", "OPENSSH PRIVATE KEY"])
        body = base._random_body(rng, string.ascii_letters + string.digits + "+/", 64)
        return f"-----BEGIN {header}-----\n{body}\n-----END {header}-----", advice
    _, prefix, alphabet, length, advice = SECRET_SPECS[label]
    return prefix + base._random_body(rng, alphabet, length), advice


def _make(rng: random.Random, review_style: str = "varied") -> dict:
    path, language = rng.choice(base._FILE_KINDS)
    label = rng.choice(LABELS)
    secret, advice = _secret(rng, label)
    context = rng.choice(CONTEXTS[language])
    added = ADDED[language].format(secret=secret)
    diff = f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1,3 +1,9 @@\n{context}\n{added}\n"
    if review_style == "original":
        review = base._review(path, label, advice)
    else:
        template = rng.choice(REVIEWS)
        replacement, where = base._REDACTED[label]
        review = template.format(path=path, label=label, advice=advice, replacement=replacement, where=where)
    return {
        "messages": [
            {"role": "system", "content": base.SYSTEM},
            {"role": "user", "content": f"Review this diff.\n\n```diff\n{diff}```"},
            {"role": "assistant", "content": review},
        ],
        "secret": secret,
        "secret_label": label,
        "path": path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="competition/data/secret-review-diverse")
    parser.add_argument("--extra", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument("--review-style", choices=("varied", "original"), default="varied")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    original = out / "original"
    original.mkdir(exist_ok=True)
    subprocess.run([sys.executable, str(HERE / "make_data.py"), "--out-dir", str(original), "--train", "3000", "--eval", "300", "--seed", "42"], check=True)
    train = [json.loads(line) for line in (original / "train.jsonl").read_text().splitlines()]
    eval_rows = [json.loads(line) for line in (original / "eval.jsonl").read_text().splitlines()]
    seen = {row["secret"] for row in train} | {row["secret"] for row in eval_rows}
    rng = random.Random(args.seed)
    extra = []
    while len(extra) < args.extra:
        row = _make(rng, args.review_style)
        if row["secret"] in seen:
            continue
        seen.add(row["secret"])
        extra.append(row)
    rows = train + extra
    (out / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (out / "eval.jsonl").write_text("".join(json.dumps(row) + "\n" for row in eval_rows), encoding="utf-8")
    print(json.dumps({"train": len(rows), "extra": len(extra), "eval": len(eval_rows), "out": str(out)}))  # noqa: T201 - CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
