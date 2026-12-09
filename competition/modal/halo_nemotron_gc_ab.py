"""Official same-job A/B for the Nemotron shape-aware recompute policy.

Base is the submitted reference commit; head is this tree. The probe points are the smallest official
items first, where the block probe measured recompute off at 1.30x to 1.41x, plus 8k batch 1 to test
the memory headroom at the policy boundary.
"""

from __future__ import annotations

import json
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
    "HALO_NEMOTRON_GC_MAX_TOKENS": "8192",
}

app = modal.App("halo-nemotron-gc-ab")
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


@app.function(image=image, gpu="H200:8", volumes={"/mnt/halo": volume}, timeout=8 * 3600)
def run() -> dict:
    os.chdir("/workspace")
    volume.reload()
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    os.makedirs("/mnt/halo/hf/datasets", exist_ok=True)
    subprocess.run(["sysctl", "-w", "net.ipv4.ip_local_port_range=32768 60999"], check=False)
    out = "/mnt/halo/nemotron-gc-ab/run"
    cmd = [
        "python", "scripts/benchmarks/reference/compare.py", "run",
        "nemotron-3.5-lightning-sft-lora-ep8",
        "--base", "e4048dd7cbbfbc71dacf58281fa0f9063675af9f",
        "--points", "1024x1,8192x1",
        "--repeats", "3",
        "--root", "/mnt/halo/nemotron-gc-ab",
        "--out", out,
        "--timeout", "1800",
    ]
    print("RUN", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, check=False)
    print("AB_RC", result.returncode, flush=True)
    volume.commit()
    record = Path(out) / "result.json"
    payload = json.loads(record.read_text()) if record.exists() else {"missing": str(record)}
    return {"returncode": result.returncode, "result": payload}


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(run.remote(), indent=2))
