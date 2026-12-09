"""Run the small CPU policy tests for the Nemotron shape policies in the Halo image."""

from __future__ import annotations

import subprocess
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
ENV = {"PYTHONPATH": "/workspace", "TOKENIZERS_PARALLELISM": "false"}

app = modal.App("halo-cpu-verify")
if modal.is_local():
    image = (
        modal.Image.from_registry(IMAGE)
        .entrypoint([])
        .env(ENV)
        .add_local_dir(
            str(Path(__file__).resolve().parents[2]),
            remote_path="/workspace",
            ignore=["checkpoints", "__pycache__", ".pytest_cache", "profiles", "competition/data"],
        )
    )
else:
    image = modal.Image.from_registry(IMAGE).entrypoint([]).env(ENV)


@app.function(image=image, timeout=1800)
def verify() -> int:
    command = [
        "python", "-m", "pytest", "-q",
        "tests/cpu/models/test_patched_layers_checkpoint.py",
        "tests/cpu/models/test_nemotron_h_patches.py",
        "-k", "fused_scan_policy or family_token_limit",
    ]
    print("RUN", " ".join(command), flush=True)
    return subprocess.run(command, cwd="/workspace", check=False).returncode


@app.local_entrypoint()
def main() -> None:
    raise SystemExit(verify.remote())
