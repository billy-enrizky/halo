"""Every number a branch's SUBMISSION.md states must appear literally in its submission.yaml.

The manifest's own rule is that the one-page description states no number the manifest does not hold, so this
compares the two texts directly rather than trusting that they agree.

    python competition/bench/check_numbers.py work ft-meta ft-hf
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

NUMBER = re.compile(r"\d+\.\d+|\b\d+/\d+\b")
MANIFEST = "competition/submission.yaml"
PAGE = "competition/SUBMISSION.md"


def branch_text(repo: Path, branch: str, name: str) -> str:
    """The file's text at ``branch``, read from Git rather than the working tree."""
    return subprocess.run(
        ["git", "show", f"{branch}:{name}"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout


def unheld_numbers(manifest: str, page: str) -> list[str]:
    """Numbers in ``page`` that ``manifest`` does not contain, in any equivalent spelling."""
    missing = []
    for token in sorted(set(NUMBER.findall(page))):
        spellings = {token, token.rstrip("0").rstrip(".")}
        if not any(spelling in manifest for spelling in spellings):
            missing.append(token)
    return missing


def main() -> int:
    repo = Path(__file__).resolve().parents[2]
    branches = sys.argv[1:] or ["work"]
    failures = 0
    for branch in branches:
        missing = unheld_numbers(branch_text(repo, branch, MANIFEST), branch_text(repo, branch, PAGE))
        failures += bool(missing)
        print(f"{branch:12s} {'OK' if not missing else 'REVIEW'} {missing}")  # noqa: T201 - CLI output
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
