"""Fused-versus-capped 8,192-token A/B for opt-nemotron on Modal 8x H200."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
ENV = {
    "PYTHONPATH": "/workspace",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "TOKENIZERS_PARALLELISM": "false",
}

app = modal.App("halo-nemotron-ab")
if modal.is_local():
    image = (
        modal.Image.from_registry(IMAGE)
        .entrypoint([])
        .env(ENV)
        .add_local_dir(
            str(Path(__file__).resolve().parents[2]),
            remote_path="/workspace",
            ignore=["checkpoints", "__pycache__", ".pytest_cache", "profiles"],
        )
    )
else:
    image = modal.Image.from_registry(IMAGE).entrypoint([]).env(ENV)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H200:8", volumes={"/mnt/halo": volume}, timeout=6 * 3600)
def run() -> int:
    os.chdir("/workspace")
    volume.reload()
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    os.makedirs("/mnt/halo/hf/datasets", exist_ok=True)
    subprocess.run(["sysctl", "-w", "net.ipv4.ip_local_port_range=32768 60999"], check=False)
    cmd = [
        "python", "scripts/benchmarks/reference/compare.py", "run",
        "nemotron-3.5-lightning-sft-lora-ep8",
        "--base", "9fca784a",
        "--points", "8192x1",
        "--repeats", "3",
        "--root", "/mnt/halo/nemotron-ab",
        "--out", "/mnt/halo/nemotron-ab/run",
        "--timeout", "1800",
    ]
    print("RUN", " ".join(cmd), flush=True)  # noqa: T201 - Modal job log
    r = subprocess.run(cmd, check=False)
    print("AB_RC", r.returncode, flush=True)  # noqa: T201
    volume.commit()
    return r.returncode
