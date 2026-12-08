#!/usr/bin/env python3
"""Redact credential-shaped example values from published Tavily artifacts.

Official provider pages contain example tokens and example hex strings. They are not real secrets, but the
repository's secret scanner treats them as Slack signing secrets. Replace them before publication and record
the redaction in the artifact metadata. Verdicts and counts are unchanged.

    python competition/bench/tavily_grounding/redact.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FILES = [
    ROOT / "competition/results/tavily-corpus.json",
    ROOT / "competition/results/tavily-grounding.json",
]

PATTERNS = [
    (re.compile(r"xox[baprs]-[^\s\"`)]{0,80}"), "[REDACTED-EXAMPLE-TOKEN]"),
    (re.compile(r"\b[0-9a-f]{32,}\b"), "[REDACTED-EXAMPLE-HEX]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED-EXAMPLE-AWS-KEY]"),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "[REDACTED-EXAMPLE-GITHUB-TOKEN]"),
    (re.compile(r"sk_live_[A-Za-z0-9]{10,}"), "[REDACTED-EXAMPLE-STRIPE-KEY]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), "[REDACTED-EXAMPLE-PRIVATE-KEY]"),
]

NOTE = "Credential-shaped example values in retrieved documentation and evidence quotes were replaced with [REDACTED-EXAMPLE-*] before publication; verdicts and counts are unchanged."


def walk(value):
    if isinstance(value, str):
        out = value
        for pattern, replacement in PATTERNS:
            out = pattern.sub(replacement, out)
        return out
    if isinstance(value, list):
        return [walk(item) for item in value]
    if isinstance(value, dict):
        return {key: walk(item) for key, item in value.items()}
    return value


for path in FILES:
    data = json.loads(path.read_text())
    redacted = walk(data)
    meta = redacted.setdefault("meta", {})
    meta["redaction"] = NOTE
    path.write_text(json.dumps(redacted, indent=2, ensure_ascii=False) + "\n")
    print(path, "redacted")
