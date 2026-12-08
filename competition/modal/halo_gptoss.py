"""Train and evaluate the ft-gpt-oss joined-span adapter on one 2x H200 node.

    modal run competition/modal/halo_gptoss.py::train_eval --steps 1200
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
app = modal.App("halo-gptoss")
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


@app.function(image=image, gpu="H200:2", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def train_eval(steps: int = 1200) -> int:
    os.chdir("/workspace")
    volume.reload()
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    os.makedirs("/mnt/halo/hf/datasets", exist_ok=True)
    data = Path("competition/data/secret-review/train-thinking.jsonl")
    if not data.is_file():
        subprocess.run(
            ["python", "competition/companion/secret_review/make_data.py", "--out-dir", "competition/data/secret-review"],
            check=True,
        )
        subprocess.run(
            [
                "python", "competition/companion/secret_review/add_reasoning.py",
                "--source", "competition/data/secret-review/train.jsonl",
                "--out", "competition/data/secret-review/train-thinking.jsonl",
                "--field", "thinking",
            ],
            check=True,
        )
    cfg = f"competition/companion/secret_review/gptoss-20b-sft-{steps}.yaml"
    out = f"/mnt/halo/checkpoints/gptoss-secret-review-joined-{steps}"
    print("TRAIN", cfg, flush=True)  # noqa: T201 - Modal job log
    r = subprocess.run(["torchrun", "--nproc_per_node=2", "scripts/training/sft.py", cfg, "--report_to=none"], check=False)
    print("TRAIN_RC", r.returncode, flush=True)  # noqa: T201
    if r.returncode != 0:
        volume.commit()
        return r.returncode
    final = Path(out) / f"checkpoint-{steps}"
    adapter = str(final if final.is_dir() else out)
    cmd = [
        "python", "competition/companion/secret_review/eval.py",
        "--tag", f"gptoss-joined-{steps}", "--limit", "300",
        "--model", "unsloth/gpt-oss-20b-BF16",
        "--revision", "cc89b3e7fd423253264883a80a4fa5abc619649f",
        "--chat-template", "jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
        "--whole-reply", "--max-new-tokens", "256",
        "--adapter", adapter, "--out-dir", "/mnt/halo/bench/companion",
    ]
    print("EVAL", " ".join(cmd), flush=True)  # noqa: T201
    e = subprocess.run(cmd, check=False)
    print("EVAL_RC", e.returncode, flush=True)  # noqa: T201
    volume.commit()
    return e.returncode

@app.function(image=image, gpu="H200:2", volumes={"/mnt/halo": volume}, timeout=6 * 3600)
def train_eval_diverse() -> int:
    os.chdir("/workspace")
    volume.reload()
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    os.makedirs("/mnt/halo/hf/datasets", exist_ok=True)
    data_dir = Path("competition/data/secret-review-diverse")
    data_dir.mkdir(parents=True, exist_ok=True)
    data_path = data_dir / "train-thinking.jsonl"
    if not data_path.is_file():
        from huggingface_hub import hf_hub_download
        src = hf_hub_download("billyenrizky/muse-secret-review-thinking-diverse", "train.jsonl", repo_type="dataset")
        data_path.write_bytes(Path(src).read_bytes())
    cfg = "competition/companion/secret_review/gptoss-20b-sft-diverse-4800.yaml"
    out = "/mnt/halo/checkpoints/gptoss-secret-review-diverse-4800"
    print("TRAIN", cfg, flush=True)  # noqa: T201 - Modal job log
    r = subprocess.run(["torchrun", "--nproc_per_node=2", "scripts/training/sft.py", cfg, "--report_to=none"], check=False)
    print("TRAIN_RC", r.returncode, flush=True)  # noqa: T201
    if r.returncode != 0:
        volume.commit()
        return r.returncode
    final = Path(out) / "checkpoint-4800"
    adapter = str(final if final.is_dir() else out)
    cmd = [
        "python", "competition/companion/secret_review/eval.py",
        "--tag", "gptoss-diverse-4800", "--limit", "300",
        "--model", "unsloth/gpt-oss-20b-BF16",
        "--revision", "cc89b3e7fd423253264883a80a4fa5abc619649f",
        "--chat-template", "jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
        "--whole-reply", "--max-new-tokens", "256",
        "--adapter", adapter, "--out-dir", "/mnt/halo/bench/companion",
    ]
    print("EVAL", " ".join(cmd), flush=True)  # noqa: T201 - Modal job log
    e = subprocess.run(cmd, check=False)
    print("EVAL_RC", e.returncode, flush=True)  # noqa: T201
    volume.commit()
    return e.returncode


@app.function(image=image, gpu="H200:2", volumes={"/mnt/halo": volume}, timeout=6 * 3600)
def train_eval_consistent() -> int:
    os.chdir("/workspace")
    volume.reload()
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    os.makedirs("/mnt/halo/hf/datasets", exist_ok=True)
    data_dir = Path("competition/data/secret-review-consistent")
    data_dir.mkdir(parents=True, exist_ok=True)
    data_path = data_dir / "train-thinking.jsonl"
    if not data_path.is_file():
        from huggingface_hub import hf_hub_download
        src = hf_hub_download("billyenrizky/muse-secret-review-thinking-consistent", "train.jsonl", repo_type="dataset")
        data_path.write_bytes(Path(src).read_bytes())
    cfg = "competition/companion/secret_review/gptoss-20b-sft-consistent-4800.yaml"
    out = "/mnt/halo/checkpoints/gptoss-secret-review-consistent-4800"
    print("TRAIN", cfg, flush=True)  # noqa: T201 - Modal job log
    r = subprocess.run(["torchrun", "--nproc_per_node=2", "scripts/training/sft.py", cfg, "--report_to=none"], check=False)
    print("TRAIN_RC", r.returncode, flush=True)  # noqa: T201
    if r.returncode != 0:
        volume.commit()
        return r.returncode
    final = Path(out) / "checkpoint-4800"
    adapter = str(final if final.is_dir() else out)
    cmd = [
        "python", "competition/companion/secret_review/eval.py",
        "--tag", "gptoss-consistent-4800", "--limit", "300",
        "--model", "unsloth/gpt-oss-20b-BF16",
        "--revision", "cc89b3e7fd423253264883a80a4fa5abc619649f",
        "--chat-template", "jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
        "--whole-reply", "--max-new-tokens", "256",
        "--adapter", adapter, "--out-dir", "/mnt/halo/bench/companion",
    ]
    print("EVAL", " ".join(cmd), flush=True)  # noqa: T201 - Modal job log
    e = subprocess.run(cmd, check=False)
    print("EVAL_RC", e.returncode, flush=True)  # noqa: T201
    volume.commit()
    return e.returncode


@app.function(image=image, gpu="H200:1", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def eval_only(adapter: str, tag: str) -> int:
    os.chdir("/workspace")
    volume.reload()
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    cmd = [
        "python", "competition/companion/secret_review/eval.py",
        "--tag", tag, "--limit", "300",
        "--model", "unsloth/gpt-oss-20b-BF16",
        "--revision", "cc89b3e7fd423253264883a80a4fa5abc619649f",
        "--chat-template", "jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
        "--whole-reply", "--max-new-tokens", "256",
        "--adapter", adapter, "--out-dir", "/mnt/halo/bench/companion",
    ]
    print("EVAL", " ".join(cmd), flush=True)  # noqa: T201
    r = subprocess.run(cmd, check=False)
    print("EVAL_RC", r.returncode, flush=True)  # noqa: T201
    volume.commit()
    return r.returncode

