"""Rerun the opt-mistral sweep on the public BF16 checkpoint.

The recorded sweep used a local BF16 conversion of the FP8 release. This app reruns the same
sweep on the public ``axolotl-ai-co/Mistral-Small-4-119B-2603-BF16`` dequant at its pinned
revision, from a fresh clone of the public fork at the submitted commit, on 8x H200 in the
Halo 1.3.0 Hopper image. It downloads the checkpoint once into the ``halo-runs`` volume, then
runs every point with ``competition/bench/compare_mistral.py``, the same harness the manifest
names, writing one record per point.

    modal run competition/modal/mistral_rerun.py::download
    modal run competition/modal/mistral_rerun.py::sweep
    modal volume get halo-runs bench/mistral-public ./competition/results/public-sweep

The point list covers the nine defined ratios and the three memory probes of the recorded
sweep, so every manifest row is re-measured on the public path: 1,024/2,048/4,096/8,192/16,384
at batch 1, 1,024x8, 2,048x4, 4,096x2, 8,192x2, 16,384x2, and 32,768 at batch 1 and 2. The
harness discards the first launch of each side as a compile warm-up and averages the rest.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
REPO = "https://github.com/billy-enrizky/halo"
COMMIT = "c38a85ff75889e8e7939779fcbbe291656f1ca77"
BASE = "e4048dd7cbbfbc71dacf58281fa0f9063675af9f"
MODEL = "axolotl-ai-co/Mistral-Small-4-119B-2603-BF16"
REVISION = "7918b06c0799750ce522f949bcc97dff2dca632a"
CONFIG = "examples/sft/mistral4/mistral4-fineweb-lora-ep8-hub.yaml"
DATA = "competition/data/mistral-fineweb-1048576"
OUT = "/mnt/halo/bench/mistral-public"

ENV = {
    "PYTHONPATH": "/workspace",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "TOKENIZERS_PARALLELISM": "false",
}

POINTS = (
    (1024, 1),
    (2048, 1),
    (4096, 1),
    (8192, 1),
    (16384, 1),
    (1024, 8),
    (2048, 4),
    (4096, 2),
    (8192, 2),
    (16384, 2),
    (32768, 1),
    (32768, 2),
)

app = modal.App("halo-mistral-rerun")
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(ENV)
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    cpu=8,
    memory=32768,
    timeout=4 * 3600,
)
def download() -> dict:
    """Snapshot the public BF16 checkpoint into the volume's Hugging Face cache."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - present in the Halo image

    os.makedirs("/mnt/halo/hf", exist_ok=True)
    path = snapshot_download(repo_id=MODEL, revision=REVISION)
    files = sorted(name for _, _, names in os.walk(path) for name in names)
    total = sum(os.path.getsize(os.path.join(root, name)) for root, _, names in os.walk(path) for name in names)
    record = {"repo": MODEL, "revision": REVISION, "snapshot": path, "files": len(files), "bytes": total}
    os.makedirs(OUT, exist_ok=True)
    Path(OUT, "model-provenance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    print("DOWNLOAD", json.dumps(record), flush=True)  # noqa: T201 - Modal job log
    return record


@app.function(
    image=image,
    gpu="H200:8",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=12 * 3600,
)
def sweep(points: str | None = None) -> list[dict]:
    """Clone the pinned public commit and run every point, resuming from committed records."""
    import os  # noqa: PLC0415

    volume.reload()
    wanted = [tuple(int(v) for v in p.split("x")) for p in points.split(",")] if points else POINTS
    repo = "/tmp/halo"
    subprocess.run(["git", "clone", "--quiet", REPO, repo], check=True)
    subprocess.run(["git", "checkout", "--quiet", COMMIT], cwd=repo, check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
    if head != COMMIT:
        raise RuntimeError(f"clone is at {head}, expected {COMMIT}")
    os.makedirs(OUT, exist_ok=True)
    summary = []
    for seq, batch in wanted:
        out = f"{OUT}/mistral-s{seq}-b{batch}.json"
        work = f"{OUT}/work-s{seq}-b{batch}"
        command = [
            "python",
            "competition/bench/compare_mistral.py",
            "--base",
            BASE,
            "--seq",
            str(seq),
            "--batch",
            str(batch),
            "--repeats",
            "3",
            "--nproc",
            "8",
            "--attn",
            "sdpa",
            "--config",
            CONFIG,
            "--data",
            DATA,
            "--data-rel",
            DATA,
            "--work-root",
            work,
            "--out",
            out,
        ]
        print("POINT-START", seq, batch, flush=True)  # noqa: T201 - Modal job log
        result = subprocess.run(command, cwd=repo, env={**os.environ, "PYTHONPATH": repo}, capture_output=True, text=True)
        lines = [line for line in result.stdout.splitlines() if line.startswith("point:")]
        print("POINT-END", seq, batch, "rc", result.returncode, lines[-1] if lines else "", flush=True)  # noqa: T201
        if result.returncode:
            print(result.stderr[-4000:], flush=True)  # noqa: T201 - Modal job log
        volume.commit()
        summary.append({"seq": seq, "batch": batch, "returncode": result.returncode, "point": lines[-1] if lines else None})
    return summary


@app.function(image=image, volumes={"/mnt/halo": volume}, cpu=2, timeout=1800)
def fetch() -> dict:
    """Return every committed record and the model provenance for the host-side record commit."""
    volume.reload()
    records = {}
    for path in sorted(Path(OUT).glob("*.json")):
        records[path.name] = json.loads(path.read_text(encoding="utf-8"))
    return records
