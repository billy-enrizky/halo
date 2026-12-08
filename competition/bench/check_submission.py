"""Check each submitted branch the way a judge opens it: clean tree, manifest, commands, artifacts.

    python competition/bench/check_submission.py work ft-meta ft-hf ft-inkling

Materialises every named branch with ``git archive``, then checks the manifest's required fields, that every
path it names exists, and that every flag in its commands is one the script accepts. CPU only, no GPU, no
network.
"""

import io
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
ROOT = Path("/tmp/halo-check-trees")
BRANCHES = sys.argv[1:] or ["work"]
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def materialize(branch: str) -> Path:
    dest = ROOT / branch
    if dest.exists():
        subprocess.run(["rm", "-rf", str(dest)], check=True)
    dest.mkdir(parents=True)
    archive = subprocess.run(["git", "archive", branch], cwd=REPO, check=True, stdout=subprocess.PIPE).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest, filter="data")
    return dest


FLAG = re.compile(r"""add_argument\(\s*["'](--[A-Za-z0-9-]+)["']""")


def python_help(tree: Path, script: str, command: str = "") -> str:
    """The script's help, and its subcommand's when the command names one.

    The official reference kit imports torch and transformers, which this CPU gate does not install, so a help that
    fails to start falls back to the flags the script's own argparse declares."""
    out = subprocess.run([sys.executable, script, "--help"], cwd=tree, capture_output=True, text=True, check=False)
    text = out.stdout + out.stderr
    if out.returncode == 0:
        words = command.split()[2:] if command else []
        if words and not words[0].startswith("-"):
            sub = subprocess.run(
                [sys.executable, script, words[0], "--help"], cwd=tree, capture_output=True, text=True, check=False
            )
            if sub.returncode == 0:
                text += "\n" + sub.stdout + sub.stderr
        return text
    source = (tree / script).read_text(errors="replace")
    return text + "\n" + "\n".join(sorted(set(FLAG.findall(source))))


def main() -> int:
    failures = 0
    for branch in BRANCHES:
        tree = materialize(branch)
        problems = []
        manifest_path = tree / "competition/submission.yaml"
        if not manifest_path.is_file():
            print(f"{branch}: MISSING manifest")  # noqa: T201 - CLI output
            failures += 1
            continue
        m = yaml.safe_load(manifest_path.read_text())
        if not HEX40.match(str(m.get("base_commit", ""))):
            problems.append("base_commit not a 40-hex halo commit")
        if m.get("final_review") is not True:
            problems.append("final_review is not true")
        if not (m.get("writeup") or "").startswith("http"):
            problems.append("writeup is not a URL")
        if not m.get("partner_tracks"):
            problems.append("no partner_tracks")
        for path in [m["run"].get("config", "")] + list(m.get("artifacts") or []):
            if path and not (tree / path).exists():
                problems.append(f"missing path: {path}")
        fin = m.get("finetune") or {}
        for key in ("recipe", "dataset_code"):
            path = fin.get(key, "")
            if path and not (tree / path).exists():
                problems.append(f"missing {key}: {path}")
        if m.get("track", "").startswith("ft-") and not fin.get("checkpoint"):
            problems.append("ft track with no checkpoint")

        for label in ("run", "eval"):
            command = (m["run"]["command"] if label == "run" else fin.get("eval_command", "")) or ""
            if label == "eval" and not command:
                continue
            parts = command.split()
            if len(parts) < 2 or parts[0] != "python":
                problems.append(f"{label} command does not start with 'python <script>'")
                continue
            script = parts[1]
            if not (tree / script).is_file():
                problems.append(f"{label} script missing: {script}")
                continue
            help_text = python_help(tree, script, command)
            flags = [p for p in parts if p.startswith("--")]
            unknown = [f for f in flags if f.split("=")[0] not in help_text]
            if unknown:
                problems.append(f"{label} unknown flags: {unknown}")
        status = "OK" if not problems else "FAIL"
        failures += bool(problems)
        print(f"{branch:12s} {m.get('track', '?'):12s} {status}")  # noqa: T201 - CLI output
        for problem in problems:
            print(f"             - {problem}")  # noqa: T201 - CLI output
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
