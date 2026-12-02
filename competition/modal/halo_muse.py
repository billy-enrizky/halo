"""Run the Muse Glimmer Halo recipe on Modal.

The image is the pinned Halo 1.3.0 Hopper image. The checkout is copied into /workspace at image
build time, so a code change requires a new Modal image build. The volume holds the Hugging Face
cache and checkpoint output across runs.

Commands:
    modal run competition/modal/halo_muse.py::run_one --config examples/sft/muse/muse-glimmer-ultrachat-lora.yaml
    modal run competition/modal/halo_muse.py::run_eight --config examples/sft/muse/muse-glimmer-ultrachat-lora.yaml
"""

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

app = modal.App("halo-muse-glimmer")
if modal.is_local():
    image = (
        modal.Image.from_registry(IMAGE)
        .entrypoint([])
        .env(ENV)
        .add_local_dir(
            str(Path(__file__).resolve().parents[2]),
            remote_path="/workspace",
            ignore=[".git", "checkpoints", "__pycache__", ".pytest_cache", "profiles"],
        )
    )
else:
    image = modal.Image.from_registry(IMAGE).entrypoint([]).env(ENV)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _run(
    config: str,
    nproc: int,
    max_steps: int | None,
    max_length: int | None,
    attn: str | None,
) -> int:
    os.chdir("/workspace")
    volume.reload()
    command = ["python", "scripts/training/sft.py", config, "--report_to=none"]
    if nproc > 1:
        command = [
            "torchrun",
            f"--nproc_per_node={nproc}",
            "scripts/training/sft.py",
            config,
            "--report_to=none",
        ]
    if max_steps is not None:
        command.append(f"--max_steps={max_steps}")
    if max_length is not None:
        command.append(f"--max_length={max_length}")
    if attn is not None:
        command.append(f"--attn_implementation={attn}")
    print("RUN", " ".join(command), flush=True)  # noqa: T201 - Modal job log
    result = subprocess.run(command, check=False)
    volume.commit()
    return result.returncode


@app.function(image=image, gpu="H200:1", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def run_one(
    config: str,
    max_steps: int | None = None,
    max_length: int | None = None,
    attn: str | None = None,
) -> int:
    return _run(config, 1, max_steps, max_length, attn)


@app.function(image=image, gpu="H200:8", volumes={"/mnt/halo": volume}, timeout=8 * 3600)
def run_eight(
    config: str,
    max_steps: int | None = None,
    max_length: int | None = None,
    attn: str | None = None,
) -> int:
    return _run(config, 8, max_steps, max_length, attn)


@app.function(
    image=image,
    volumes={"/mnt/halo": volume},
    cpu=8,
    memory=32768,
    timeout=2 * 3600,
)
def build_tokens(out_dir: str, target_tokens: int = 1_048_576) -> dict:
    """Tokenize a FineWeb-Edu slice with the Muse Glimmer tokenizer into a datatrove folder."""
    import numpy as np  # noqa: PLC0415 - Halo image dependency, absent on the Modal client
    from datasets import load_dataset  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    volume.reload()
    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        data_files="sample/10BT/000_00000.parquet",
        split="train",
        revision="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
        verification_mode="no_checks",
    )
    tokenizer = AutoTokenizer.from_pretrained(
        "meta-models/Muse-Glimmer-30B",
        revision="1297fd7dfeac4598948a5d15886968435c81c2b7",
    )
    ids: list[int] = []
    ends: list[int] = []
    eos = tokenizer.eos_token_id
    for row in dataset:
        text = row["text"]
        if not text:
            continue
        ids.extend(tokenizer(text, add_special_tokens=False)["input_ids"])
        if eos is not None:
            ids.append(eos)
        ends.append(len(ids))
        if len(ids) >= target_tokens:
            break
    if len(ids) < target_tokens:
        raise RuntimeError(f"FineWeb slice held {len(ids)} tokens, wanted {target_tokens}")
    ids = ids[:target_tokens]
    ends = [end for end in ends if end < target_tokens]
    ends.append(target_tokens)
    path = Path("/mnt/halo") / out_dir
    path.mkdir(parents=True, exist_ok=True)
    np.asarray(ids, dtype="<u4").tofile(path / "000_00000.ds")
    np.asarray(ends, dtype="<u8").tofile(path / "000_00000.ds.index")
    (path / "000_00000.ds.metadata").write_text("meta-models/Muse-Glimmer-30B|4\n", encoding="utf-8")
    volume.commit()
    return {
        "path": str(path),
        "tokens": len(ids),
        "documents": len(ends),
        "bytes": (path / "000_00000.ds").stat().st_size,
    }


@app.function(image=image, volumes={"/mnt/halo": volume}, cpu=4, memory=16384, timeout=3600)
def run_cpu_tests(paths: str) -> int:
    os.chdir("/workspace")
    return subprocess.run(["python", "-m", "pytest", "-q", *paths.split(",")], check=False).returncode
