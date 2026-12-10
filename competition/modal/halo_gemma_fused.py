"""Modal harness for the Gemma 4 wrapper fused-head experiment.

Builds the Halo 1.3.0 Hopper image with a staged checkout, mounts the shared ``halo-runs`` volume for the
Hugging Face cache and result files, and runs the CPU tests, the H200 parity probe, and the official
reference-kit A/B. The staged checkout must be a full git clone so the reference driver can ``git archive``
the base commit.

Commands (from the staged checkout's root):

    HALO_STAGE=/tmp/halo-stage modal run competition/modal/halo_gemma_fused.py::cpu_tests
    HALO_STAGE=/tmp/halo-stage modal run competition/modal/halo_gemma_fused.py::parity --seq 1024
    HALO_STAGE=/tmp/halo-stage modal run competition/modal/halo_gemma_fused.py::reference_run_ep2 \
        --row gemma4-26b-a4b-sft-ep2 --points 8192x1 --repeats 3 --base 31e92961 --tag 8k-gate
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
STAGE = os.environ.get("HALO_STAGE", "/tmp/halo-gemma-fused-stage")
ENV = {
    "PYTHONPATH": "/workspace",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONDONTWRITEBYTECODE": "1",
}

app = modal.App("halo-gemma-fused")
if modal.is_local():
    image = (
        modal.Image.from_registry(IMAGE)
        .entrypoint([])
        .env(ENV)
        .add_local_dir(
            STAGE,
            remote_path="/workspace",
            ignore=[".venv", "__pycache__", ".pytest_cache", "local_docs", "*.pyc"],
        )
        .add_local_file(
            "competition/modal/sitecustomize.py",
            "/usr/local/lib/python3.12/dist-packages/sitecustomize.py",
        )
    )
else:
    image = modal.Image.from_registry(IMAGE).entrypoint([]).env(ENV)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _tail(text: str, limit: int = 16000) -> str:
    return text[-limit:]


def _run(command: list[str], *, cwd: str = "/workspace", timeout: int | None = None) -> dict:
    proc = subprocess.run(
        command,
        cwd=cwd,
        env={**os.environ, **ENV},
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    return {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


@app.function(image=image, cpu=4, memory=8192, volumes={"/mnt/halo": volume}, timeout=3600)
def probe() -> dict:
    """List the shared volume's model and dataset caches before paying for a GPU."""
    os.chdir("/workspace")
    volume.reload()
    hub = Path("/mnt/halo/hf/hub")
    datasets = Path("/mnt/halo/hf/datasets")
    found = []
    for root in (hub, datasets):
        if root.is_dir():
            found.extend(str(path.relative_to(root)) for path in sorted(root.iterdir())[:40])
    result = {
        "workspace_head": _run(["git", "rev-parse", "HEAD"])["stdout"].strip(),
        "base_present": _run(["git", "cat-file", "-t", "31e92961"])["returncode"] == 0,
        "hub_entries": found,
        "gemma_snapshots": [str(p) for p in hub.glob("models--google--gemma-4-26B-A4B-it/snapshots/*")],
        "ultrachat_present": any("ultrachat" in entry.lower() for entry in found),
    }
    print(json.dumps(result, indent=2), flush=True)  # noqa: T201 - Modal job log
    return result


@app.function(image=image, cpu=8, memory=32768, volumes={"/mnt/halo": volume}, timeout=2 * 3600)
def cpu_tests(
    paths: str = (
        "tests/cpu/model_loading/test_liger_head_transform.py,"
        "tests/cpu/model_loading/test_liger_text_only_composite.py,"
        "tests/cpu/model_loading/test_liger_family_coverage.py"
    ),
) -> dict:
    os.chdir("/workspace")
    volume.reload()
    result = _run([sys.executable, "-m", "pytest", "-q", *paths.split(",")])
    volume.commit()
    payload = {
        "returncode": result["returncode"],
        "stdout": _tail(result["stdout"], 24000),
        "stderr": _tail(result["stderr"], 8000),
    }
    print(json.dumps(payload, indent=2), flush=True)  # noqa: T201 - Modal job log
    return payload


@app.function(image=image, gpu="H200:1", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def parity(seq: int = 1024, lora_r: int = 16, lora_alpha: int = 32) -> dict:
    """Native wrapper head vs the fused wrapper head on the same weights, one H200."""
    import numpy as np  # noqa: PLC0415 - Halo image dependency
    import torch  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415
    from transformers import AutoConfig, AutoModelForImageTextToText  # noqa: PLC0415

    from halo.model_loading.liger.dispatch import apply_liger_kernel, fused_loss_applied  # noqa: PLC0415
    from halo.model_loading.model_preparation import apply_family_patches  # noqa: PLC0415

    os.chdir("/workspace")
    volume.reload()
    model_id = "google/gemma-4-26B-A4B-it"
    revision = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
    config = AutoConfig.from_pretrained(model_id, revision=revision)
    apply_family_patches(config, "sdpa")
    applied = apply_liger_kernel(config, {"fused_linear_cross_entropy": True})
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        revision=revision,
        config=config,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    forward_module = getattr(type(base).forward, "__module__", None)
    model = get_peft_model(
        model,
        LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
        ),
    )
    model.train()
    model.config.use_cache = False
    ids = np.fromfile("competition/data/gemma-fineweb-1048576/000_00000.ds", dtype="<u4", count=seq)
    input_ids = torch.tensor(ids, dtype=torch.long, device="cuda").unsqueeze(0)
    labels = input_ids.clone()
    labels[:, :8] = -100
    attention_mask = torch.ones_like(input_ids)

    def grads() -> dict[str, torch.Tensor]:
        return {
            name: parameter.grad.detach().float().cpu()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and parameter.grad is not None
        }

    torch.cuda.reset_peak_memory_stats()
    native = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, skip_logits=False)
    native.loss.backward()
    native_grads = grads()
    native_peak = torch.cuda.max_memory_allocated() / 2**30
    model.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()
    fused = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, skip_logits=True)
    fused.loss.backward()
    fused_grads = grads()
    fused_peak = torch.cuda.max_memory_allocated() / 2**30

    if set(native_grads) != set(fused_grads):
        raise RuntimeError("native and fused runs did not produce the same trainable gradient names")
    dot = native_sq = fused_sq = max_abs = 0.0
    for name in native_grads:
        a, b = native_grads[name].flatten(), fused_grads[name].flatten()
        dot += float(torch.dot(a, b))
        native_sq += float(torch.dot(a, a))
        fused_sq += float(torch.dot(b, b))
        max_abs = max(max_abs, float((a - b).abs().max()))
    result = {
        "model_id": model_id,
        "revision": revision,
        "model_class": type(base).__name__,
        "forward_module": forward_module,
        "fused_loss_applied": fused_loss_applied(base.config),
        "applied": applied,
        "seq": seq,
        "batch": 1,
        "lora": f"r{lora_r}, alpha {lora_alpha}, language-model q/k/v/o",
        "trainable_tensors": len(native_grads),
        "native_loss": float(native.loss.detach()),
        "fused_loss": float(fused.loss.detach()),
        "loss_abs_delta": abs(float(native.loss.detach()) - float(fused.loss.detach())),
        "native_peak_gb": native_peak,
        "fused_peak_gb": fused_peak,
        "gradient_cosine": dot / max(native_sq**0.5 * fused_sq**0.5, 1e-30),
        "gradient_max_abs_delta": max_abs,
        "gradient_native_norm": native_sq**0.5,
        "gradient_fused_norm": fused_sq**0.5,
        "hardware": "one H200",
    }
    out = Path(f"/mnt/halo/bench/gemma-wrapper-parity-{seq}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    print(json.dumps(result, indent=2), flush=True)  # noqa: T201 - Modal job log
    return result


def _reference_driver(
    row: str, points: str, repeats: int, base: str, tag: str, extra: list[str] | None = None
) -> dict:
    os.chdir("/workspace")
    subprocess.run(["sysctl", "-w", "net.ipv4.ip_local_port_range=32768 60999"], check=False)
    volume.reload()
    out = Path("/mnt/halo/reference/results") / f"{row}-{tag}"
    command = [
        sys.executable,
        "scripts/benchmarks/reference/compare.py",
        "run",
        row,
        "--base",
        base,
        "--points",
        points,
        "--repeats",
        str(repeats),
        "--root",
        "/mnt/halo/reference",
        "--out",
        str(out),
        *(extra or []),
    ]
    print("RUN", " ".join(command), flush=True)  # noqa: T201 - Modal job log
    result = _run(command)
    volume.commit()
    result_path = out / "result.json"
    payload = json.loads(result_path.read_text()) if result_path.is_file() else None
    response = {
        "command": command,
        "returncode": result["returncode"],
        "stdout": _tail(result["stdout"], 24000),
        "stderr": _tail(result["stderr"], 8000),
        "result_path": str(result_path),
        "result": payload,
    }
    print(json.dumps(response, indent=2), flush=True)  # noqa: T201 - Modal job log
    return response


@app.function(image=image, gpu="H200:2", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def measure_ep2(
    row: str = "gemma4-26b-a4b-sft-ep2",
    point: str = "1024x1",
    tag: str = "smoke",
    timeout: float = 2400,
) -> dict:
    """One head-tree launch through the official kit, no base side: the trainer smoke test before the paid A/B."""
    os.chdir("/workspace")
    volume.reload()
    out = Path("/mnt/halo/reference/measure") / f"{row}-{tag}"
    command = [
        sys.executable,
        "scripts/benchmarks/reference/compare.py",
        "measure",
        row,
        "--point",
        point,
        "--root",
        "/mnt/halo/reference",
        "--out",
        str(out),
        "--timeout",
        str(timeout),
    ]
    print("RUN", " ".join(command), flush=True)  # noqa: T201 - Modal job log
    result = _run(command)
    volume.commit()
    result_path = out / "measure.json"
    payload = json.loads(result_path.read_text()) if result_path.is_file() else None
    response = {
        "command": command,
        "returncode": result["returncode"],
        "stdout": _tail(result["stdout"], 24000),
        "stderr": _tail(result["stderr"], 8000),
        "result_path": str(result_path),
        "result": payload,
    }
    print(json.dumps(response, indent=2), flush=True)  # noqa: T201 - Modal job log
    return response


@app.function(image=image, gpu="H200:2", volumes={"/mnt/halo": volume}, timeout=12 * 3600)
def reference_run_ep2(
    row: str = "gemma4-26b-a4b-sft-ep2",
    points: str = "8192x1",
    repeats: int = 3,
    base: str = "31e92961",
    tag: str = "8k-gate",
    timeout: float = 2400,
) -> dict:
    return _reference_driver(row, points, repeats, base, tag, ["--timeout", str(timeout)])


@app.function(image=image, gpu="H200:8", volumes={"/mnt/halo": volume}, timeout=12 * 3600)
def reference_run_ep8(
    row: str = "gemma4-26b-a4b-sft-ep8",
    points: str = "8192x1",
    repeats: int = 3,
    base: str = "31e92961",
    tag: str = "8k-gate-ep8",
    timeout: float = 2400,
) -> dict:
    return _reference_driver(row, points, repeats, base, tag, ["--timeout", str(timeout)])

@app.function(image=image, gpu="H200:2", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def branch_compare() -> dict:
    """The branch's own LoRA recipe, base e4048dd7 against this tree at 8k batch 1."""
    os.chdir("/workspace")
    volume.reload()
    subprocess.run(["sysctl", "-w", "net.ipv4.ip_local_port_range=32768 60999"], check=False)
    command = [
        sys.executable,
        "competition/bench/compare_reference.py",
        "--base", "e4048dd7cbbfbc71dacf58281fa0f9063675af9f",
        "--seq", "8192",
        "--repeats", "3",
        "--nproc", "2",
        "--attn", "sdpa",
        "--config", "examples/sft/gemma4/gemma4-fineweb-lora.yaml",
        "--data", "competition/data/gemma-fineweb-1048576",
        "--data-rel", "competition/data/gemma-fineweb-1048576",
        "--out", "/mnt/halo/reference/results/gemma-branch-8k.json",
    ]
    print("RUN", " ".join(command), flush=True)
    result = _run(command)
    volume.commit()
    print(json.dumps(result, indent=2), flush=True)
    return result

@app.function(image=image, gpu="H200:2", volumes={"/mnt/halo": volume}, timeout=12 * 3600)
def branch_sweep() -> dict:
    """The branch recipe as written on both sides, base e4048dd7 against this tree, the full point set."""
    os.chdir("/workspace")
    volume.reload()
    subprocess.run(["sysctl", "-w", "net.ipv4.ip_local_port_range=32768 60999"], check=False)
    points = [(1024, 1), (1024, 8), (2048, 1), (2048, 4), (4096, 1), (4096, 2),
              (8192, 1), (8192, 2), (16384, 1), (16384, 2), (32768, 1)]
    results = []
    for seq, batch in points:
        out = f"/mnt/halo/reference/results/gemma-corrected-{seq}x{batch}.json"
        command = [
            sys.executable, "competition/bench/compare_reference.py",
            "--base", "e4048dd7cbbfbc71dacf58281fa0f9063675af9f",
            "--seq", str(seq), "--batch", str(batch), "--steps", "25", "--repeats", "3",
            "--nproc", "2", "--attn", "sdpa",
            "--config", "examples/sft/gemma4/gemma4-fineweb-lora.yaml",
            "--data", "competition/data/gemma-fineweb-1048576",
            "--data-rel", "competition/data/gemma-fineweb-1048576",
            "--work-root", f"/mnt/halo/reference/work-gemma-corrected-{seq}x{batch}",
            "--out", out,
        ]
        print("RUN", seq, batch, " ".join(command), flush=True)
        r = _run(command)
        results.append({"seq": seq, "batch": batch, "returncode": r["returncode"], "out": out, "stdout_tail": _tail(r["stdout"], 2000)})
        volume.commit()
    return {"results": results}
