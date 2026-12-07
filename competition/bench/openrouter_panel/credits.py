"""Read OpenRouter credit balance and key usage. Never prints the key."""
from __future__ import annotations
import os as _os
import pathlib as _pathlib
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", "..", ".."))
ROOT = _pathlib.Path(_os.environ.get("OPENROUTER_PANEL_ROOT", _HERE))
ENVFILE = _pathlib.Path(_os.environ.get("BASETEN_ENV_FILE", "/tmp/halo-env"))
REPLIES = _pathlib.Path(_os.environ.get("BASETEN_REPLIES", _os.path.join(_HERE, "baseten-replies.jsonl")))
EVAL = _pathlib.Path(_os.environ.get("SECRET_REVIEW_EVAL", _os.path.join(_REPO, "competition", "data", "secret-review", "eval.jsonl")))
_LEAKDIR = _os.path.join(_REPO, "competition", "companion", "secret_review")

import json
import logging
import urllib.request
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("credits")


def read_key() -> str:
    for line in ENVFILE.read_text().splitlines():
        line = line.strip()
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OPENROUTER_API_KEY not found in /tmp/halo-env")


def get(path: str, key: str) -> dict:
    req = urllib.request.Request(
        f"https://openrouter.ai/api/v1{path}",
        headers={"Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def main() -> None:
    key = read_key()
    out = {"credits": get("/credits", key), "key": get("/key", key)}
    log.info(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
