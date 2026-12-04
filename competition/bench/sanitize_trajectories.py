"""Redact secrets and personal paths from agent session logs before they are published.

    python competition/bench/sanitize_trajectories.py --env /path/.env --out /tmp/traj/clean FILE...

Two passes. First, every value in the named `.env` is replaced wherever it appears, so the live keys this work
used cannot survive even if a tool echoed one. Second, token shapes are replaced by kind: provider prefixes,
PEM blocks, JWTs and long high-entropy runs. The home directory is rewritten to `/home/user`, because the logs
carry absolute paths that are not secret but are nobody else's business.

Nothing here prints a secret: matches are counted, never shown.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PATTERNS = (
    (re.compile(r"hf_[A-Za-z0-9]{30,}"), "[REDACTED:hf-token]"),
    (re.compile(r"wcu?s-[A-Za-z0-9-]{20,}"), "[REDACTED:whitecircle-key]"),
    (re.compile(r"\bv1\.[A-Za-z0-9._-]{40,}"), "[REDACTED:nebius-key]"),
    (re.compile(r"sk-[A-Za-z0-9]{20,}"), "[REDACTED:sk-key]"),
    (re.compile(r"ghp_[A-Za-z0-9]{30,}"), "[REDACTED:github-token]"),
    (re.compile(r"xoxb-[A-Za-z0-9-]{20,}"), "[REDACTED:slack-token]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED:aws-key]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), "[REDACTED:private-key]"),
    (re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"), "[REDACTED:jwt]"),
    (re.compile(r"\b[0-9a-f]{40,}\b"), "[REDACTED:long-hex]"),
)
PATH_RULES = (
    (re.compile(r"/Users/billy"), "/home/user"),
    (re.compile(r"/home/billy"), "/home/user"),
    # Other projects that appear in shell output do not belong in a public trajectory.
    (re.compile(r"[A-Za-z0-9_.-]*AECON[A-Za-z0-9_.-]*"), "[REDACTED:other-project]"),
    (re.compile(r"openbrowser-production"), "[REDACTED:other-project]"),
)


def env_values(path: Path) -> dict[str, str]:
    values = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        if len(value) >= 12:
            values[name.strip()] = value
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="/Users/billy/Documents/open-spark-kernel/.env")
    parser.add_argument("--out", required=True)
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()

    secrets = env_values(Path(args.env))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for source in args.files:
        path = Path(source)
        text = path.read_text(encoding="utf-8", errors="replace")
        hits = {}
        for name, value in secrets.items():
            if value in text:
                hits[f"env:{name}"] = text.count(value)
                text = text.replace(value, f"[REDACTED:{name}]")
        for pattern, replacement in PATTERNS:
            found = len(pattern.findall(text))
            if found:
                hits[replacement] = hits.get(replacement, 0) + found
                text = pattern.sub(replacement, text)
        for pattern, replacement in PATH_RULES:
            found = len(pattern.findall(text))
            if found:
                hits["path"] = hits.get("path", 0) + found
                text = pattern.sub(replacement, text)
        target = out / path.name
        target.write_text(text, encoding="utf-8")
        report[path.name] = {"bytes": target.stat().st_size, "redactions": hits}
    print(json.dumps({"env_names": sorted(secrets), "files": report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
