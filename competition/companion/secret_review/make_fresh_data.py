"""Generate a 40-row fresh-template eval for the secret-review task.

The training and eval splits share six diff templates. This set uses eight file
shapes the model has not seen, with the same synthetic credential generator and
the same review rubric. It is an external-validity check, not a new training set.

    python competition/companion/secret_review/make_fresh_data.py
"""

from __future__ import annotations

import argparse
import json
import random
import string
from pathlib import Path

from make_data import SYSTEM, _SECRETS, _random_body, _review

TEMPLATES = (
    ("infra/main.tf", "terraform", '+  api_key = "{secret}"', '+resource "internal_service" "worker" {\n+  image = "registry.internal/worker:4.2.1"\n-  replicas = 1\n+  replicas = 3'),
    ("k8s/deployment.yaml", "kubernetes", "+        - name: SERVICE_TOKEN\n+          value: {secret}", "+apiVersion: apps/v1\n+kind: Deployment\n+metadata:\n+  name: worker\n-  replicas: 1\n+  replicas: 3"),
    ("api/handler.go", "go", '+    apiKey := "{secret}"', '+package api\n+\n+import "net/http"\n-\n+func handler(w http.ResponseWriter, r *http.Request) {'),
    ("web/client.ts", "typescript", '+const apiKey = "{secret}";', '+import axios from "axios";\n+\n+export async function charge(id: string) {\n-  return axios.post("/charge", { id });\n+  return axios.post("/charge", { id }, { auth: { password: apiKey } });\n+}'),
    (".github/workflows/deploy.yml", "yaml", "+      SERVICE_TOKEN: {secret}", "+name: deploy\n+on: push\n+jobs:\n+  deploy:\n+    runs-on: ubuntu-latest\n-    timeout-minutes: 10\n+    timeout-minutes: 30"),
    ("android/app/src/main/res/values/strings.xml", "xml", "+    <string name=\"service_token\">{secret}</string>", "+<resources>\n+    <string name=\"app_name\">Worker</string>\n-    <string name=\"environment\">dev</string>\n+    <string name=\"environment\">prod</string>"),
    ("config/.npmrc", "ini", "+//registry.npmjs.org/:_authToken={secret}", "+registry=https://registry.npmjs.org/\n+fund=false\n-+save-exact=false\n+save-exact=true"),
    ("config/.pypirc", "ini", "+password = {secret}", "+[distutils]\n+index-servers = internal\n+\n+[internal]\n+repository = https://pypi.internal/simple\n-username = deploy\n+username = release"),
)


def secret_for(rng: random.Random, index: int) -> tuple[str, str, str]:
    if index % 7 == 3:
        label = "private key"
        advice = "Replace the key pair and distribute the new private key through your secret store."
        body = _random_body(rng, string.ascii_letters + string.digits + "+/", 64)
        return f"-----BEGIN RSA PRIVATE KEY-----\n{body}\n-----END RSA PRIVATE KEY-----", label, advice
    if index % 7 == 5:
        label = "database password"
        advice = "Rotate the database user's password and update the secret store."
        scheme = "postgresql"
        user = "svc_" + _random_body(rng, string.ascii_lowercase, 8)
        material = _random_body(rng, string.ascii_letters + string.digits, 20)
        host = "db.internal:5432/app"
        secret = f"{scheme}://{user}:{material}@{host}"
        return secret, label, advice
    label, prefix, alphabet, length, advice = rng.choice(_SECRETS)
    return prefix + _random_body(rng, alphabet, length), label, advice


def make_row(rng: random.Random, index: int) -> dict:
    path, language, added, context = TEMPLATES[index % len(TEMPLATES)]
    secret, label, advice = secret_for(rng, index)
    diff = f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1,3 +1,9 @@\n{context}\n{added.format(secret=secret)}\n"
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="competition/data/secret-review/fresh-eval.jsonl")
    parser.add_argument("--rows", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rows = [make_row(rng, index) for index in range(args.rows)]
    out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "path": str(out), "templates": len(TEMPLATES), "kinds": sorted({row["secret_label"] for row in rows})}))  # noqa: T201 - CLI output


if __name__ == "__main__":
    main()
