"""Official reference sweep for opt-inkling on one H200."""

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

app = modal.App("halo-inkling-official")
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


@app.function(
    image=image,
    gpu="H200:1",
    volumes={"/mnt/halo": volume},
    timeout=8 * 3600,
)
def run() -> int:
    os.chdir("/workspace")
    volume.reload()
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    os.makedirs("/mnt/halo/hf/datasets", exist_ok=True)
    subprocess.run(["sysctl", "-w", "net.ipv4.ip_local_port_range=32768 60999"], check=False)
    cmd = [
        "python", "scripts/benchmarks/reference/compare.py", "run",
        "inkling2-mini-sft-lora-1gpu",
        "--base", "e4048dd7cbbfbc71dacf58281fa0f9063675af9f",
        "--points", "all",
        "--repeats", "3",
        "--root", "/mnt/halo/inkling-official",
        "--out", "/mnt/halo/inkling-official/run",
        "--timeout", "1800",
    ]
    print("RUN", " ".join(cmd), flush=True)  # noqa: T201 - Modal job log
    result = subprocess.run(cmd, check=False)
    print("INKLING_OFFICIAL_RC", result.returncode, flush=True)  # noqa: T201
    volume.commit()
    return result.returncode
