"""Run the Muse Glimmer Halo recipe on Modal.

The image is the pinned Halo 1.3.0 Hopper image. The checkout is copied into /workspace at image
build time, so a code change requires a new Modal image build. The volume holds the Hugging Face
cache and checkpoint output across runs.

Commands:
    modal run competition/modal/halo_muse.py::run_one --config examples/sft/muse/muse-glimmer-ultrachat-lora.yaml
    modal run competition/modal/halo_muse.py::run_eight --config examples/sft/muse/muse-glimmer-ultrachat-lora.yaml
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
            ignore=["checkpoints", "__pycache__", ".pytest_cache", "profiles"],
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
    batch: int | None = None,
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
    if batch is not None:
        command.append(f"--per_device_train_batch_size={batch}")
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
    batch: int | None = None,
) -> int:
    return _run(config, 1, max_steps, max_length, attn, batch)


@app.function(image=image, gpu="H200:8", volumes={"/mnt/halo": volume}, timeout=8 * 3600)
def run_eight(
    config: str,
    max_steps: int | None = None,
    max_length: int | None = None,
    attn: str | None = None,
    batch: int | None = None,
) -> int:
    return _run(config, 8, max_steps, max_length, attn, batch)


@app.function(
    image=image,
    volumes={"/mnt/halo": volume},
    cpu=8,
    memory=32768,
    timeout=2 * 3600,
)
def build_tokens(
    out_dir: str,
    target_tokens: int = 1_048_576,
    model: str = "meta-models/Muse-Glimmer-30B",
    revision: str = "1297fd7dfeac4598948a5d15886968435c81c2b7",
) -> dict:
    """Tokenize a FineWeb-Edu slice with one model's tokenizer into a datatrove folder."""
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
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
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
    (path / "000_00000.ds.metadata").write_text(f"{model}|4\n", encoding="utf-8")
    volume.commit()
    return {
        "path": str(path),
        "tokens": len(ids),
        "documents": len(ends),
        "bytes": (path / "000_00000.ds").stat().st_size,
    }


@app.function(image=image, volumes={"/mnt/halo": volume}, cpu=4, memory=16384, timeout=3600)
def regen_registry_golden() -> str:
    """Regenerate the registry-order golden in the image and copy it to the volume."""
    import shutil  # noqa: PLC0415 - Modal client does not import the Halo image's modules

    os.chdir("/workspace")
    volume.reload()
    code = subprocess.run(
        ["python", "-m", "tests.common.goldens.registry_order", "--regen"], check=False
    ).returncode
    target = Path("/mnt/halo/bench/registry_order.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2("tests/common/goldens/registry_order.json", target)
    volume.commit()
    return json.dumps({"returncode": code, "path": str(target)})


@app.function(image=image, volumes={"/mnt/halo": volume}, cpu=4, memory=16384, timeout=3600)
def run_cpu_tests(paths: str) -> int:
    os.chdir("/workspace")
    return subprocess.run(["python", "-m", "pytest", "-q", *paths.split(",")], check=False).returncode


@app.function(
    image=image,
    gpu="H200:1",
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def parity(seq: int = 1024) -> dict:
    """Compare the native softcapped head with Liger's fused loss on one batch and one model."""
    import numpy as np  # noqa: PLC0415 - Halo image dependency, absent on the Modal client
    import torch  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415
    from transformers import AutoConfig, AutoModelForImageTextToText  # noqa: PLC0415

    from halo.model_loading.liger.dispatch import apply_liger_kernel  # noqa: PLC0415
    from halo.model_loading.model_preparation import apply_family_patches  # noqa: PLC0415

    os.chdir("/workspace")
    volume.reload()
    model_id = "meta-models/Muse-Glimmer-30B"
    revision = "1297fd7dfeac4598948a5d15886968435c81c2b7"
    config = AutoConfig.from_pretrained(model_id, revision=revision)
    apply_family_patches(config, "flash_attention_3")
    apply_liger_kernel(config, {"fused_linear_cross_entropy": True})
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        revision=revision,
        config=config,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_3",
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)",
        ),
    )
    model.train()
    model.config.use_cache = False
    ids = np.fromfile("competition/data/muse-fineweb-1048576/000_00000.ds", dtype="<u4", count=seq)
    input_ids = torch.tensor(ids, dtype=torch.long, device="cuda").unsqueeze(0)
    labels = input_ids.clone()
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
    dot = 0.0
    native_sq = 0.0
    fused_sq = 0.0
    max_abs = 0.0
    for name in native_grads:
        a, b = native_grads[name].flatten(), fused_grads[name].flatten()
        dot += float(torch.dot(a, b))
        native_sq += float(torch.dot(a, a))
        fused_sq += float(torch.dot(b, b))
        max_abs = max(max_abs, float((a - b).abs().max()))
    cosine = dot / max(native_sq**0.5 * fused_sq**0.5, 1e-30)
    result = {
        "seq": seq,
        "native_loss": float(native.loss.detach()),
        "fused_loss": float(fused.loss.detach()),
        "loss_abs_delta": abs(float(native.loss.detach()) - float(fused.loss.detach())),
        "native_peak_gb": native_peak,
        "fused_peak_gb": fused_peak,
        "gradient_cosine": cosine,
        "gradient_max_abs_delta": max_abs,
        "gradient_native_norm": native_sq**0.5,
        "gradient_fused_norm": fused_sq**0.5,
    }
    out = Path(f"/mnt/halo/bench/parity-{seq}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return result


def _last_metric(text: str, name: str) -> float | None:
    import re  # noqa: PLC0415

    matches = re.findall(rf"'{name}':\s*'([0-9.eE+-]+)'", text)
    return float(matches[-1]) if matches else None


@app.function(image=image, gpu="H200:8", volumes={"/mnt/halo": volume}, timeout=12 * 3600)
def sweep(
    config: str,
    baseline: str,
    seqs: str,
    repeats: int = 3,
    steps: int = 4,
    batch: int = 1,
    attn: str = "flash_attention_3",
    hardware: str = "h200",
) -> str:
    """Run paired base and fused launches at each sequence length, writing every log and parsed result."""
    os.chdir("/workspace")
    volume.reload()
    log_dir = Path("/mnt/halo/bench/logs/sweep")
    log_dir.mkdir(parents=True, exist_ok=True)
    out = Path(f"/mnt/halo/bench/sweep-{hardware}-b{batch}.json")
    if hardware == "h200":
        legacy = Path(f"/mnt/halo/bench/sweep-b{batch}.json")
        if legacy.is_file() and not out.is_file():
            out = legacy
    results = json.loads(out.read_text()) if out.is_file() else []
    done = {
        (record["seq"], record["batch"], record["repeat"], record["side"])
        for record in results
        if record.get("status") in ("ok", "oom")
    }
    for seq in (int(value) for value in seqs.split(",")):
        for repeat in range(repeats):
            sides = (("base", baseline), ("fused", config))
            if repeat % 2:
                sides = sides[::-1]
            for label, cfg in sides:
                if (seq, batch, repeat + 1, label) in done:
                    continue
                command = [
                    "torchrun",
                    "--nproc_per_node=8",
                    "scripts/training/sft.py",
                    cfg,
                    "--report_to=none",
                    f"--max_steps={steps}",
                    f"--max_length={seq}",
                    f"--per_device_train_batch_size={batch}",
                    f"--attn_implementation={attn}",
                ]
                print("RUN", " ".join(command), flush=True)  # noqa: T201 - Modal job log
                proc = subprocess.run(command, capture_output=True, text=True, check=False)
                log_path = log_dir / f"{label}-s{seq}-b{batch}-r{repeat + 1}.log"
                log_path.write_text(proc.stdout + proc.stderr, encoding="utf-8")
                record = {
                    "seq": seq,
                    "batch": batch,
                    "repeat": repeat + 1,
                    "side": label,
                    "returncode": proc.returncode,
                    "step_time_seconds": _last_metric(proc.stdout + proc.stderr, "step_time_seconds"),
                    "avg_step_time_seconds": _last_metric(proc.stdout + proc.stderr, "avg_step_time_seconds"),
                    "step_tokens_per_second": _last_metric(proc.stdout + proc.stderr, "step_tokens_per_second"),
                    "peak_allocated_gb": _last_metric(proc.stdout + proc.stderr, "peak_allocated_gb"),
                    "log": str(log_path),
                }
                if proc.returncode != 0:
                    record["status"] = "oom" if "OutOfMemoryError" in proc.stdout + proc.stderr else "failed"
                else:
                    record["status"] = "ok"
                results.append(record)
                out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
                volume.commit()
    return json.dumps(results)


@app.function(image=image, gpu="H200:2", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def compare_gemma(
    base: str,
    seq: int = 4096,
    batch: int = 1,
    repeats: int = 1,
    steps: int = 3,
    attn: str = "sdpa",
    tag: str = "gemma",
) -> int:
    """The paired comparison on the Gemma recipe: two H200, EP2, one point."""
    os.chdir("/workspace")
    volume.reload()
    code = subprocess.run(
        [
            "python",
            "competition/bench/compare_muse.py",
            "--base",
            base,
            "--seq",
            str(seq),
            "--batch",
            str(batch),
            "--repeats",
            str(repeats),
            "--steps",
            str(steps),
            "--nproc",
            "2",
            "--attn",
            attn,
            "--config",
            "examples/sft/gemma4/gemma4-fineweb-lora.yaml",
            "--data",
            "/mnt/halo/bench/tokens/gemma-fineweb-1048576",
            "--data-rel",
            "competition/data/gemma-fineweb-1048576",
            "--work-root",
            f"/mnt/halo/bench/{tag}-s{seq}-b{batch}",
            "--out",
            f"/mnt/halo/bench/{tag}-s{seq}-b{batch}.json",
        ],
        check=False,
    ).returncode
    volume.commit()
    return code


@app.function(image=image, gpu="H200:2", volumes={"/mnt/halo": volume}, timeout=12 * 3600)
def gemma_sweep(base: str, points: str, repeats: int = 3, steps: int = 4, sides: str = "both") -> str:
    """Every SEQ:BATCH point of the Gemma comparison, resumable, committing after each point."""
    os.chdir("/workspace")
    volume.reload()
    summary = []
    for point in points.split(","):
        seq, batch = (int(value) for value in point.split(":"))
        tag = f"gemma-s{seq}-b{batch}"
        code = subprocess.run(
            [
                "python",
                "competition/bench/compare_muse.py",
                "--base",
                base,
                "--seq",
                str(seq),
                "--batch",
                str(batch),
                "--repeats",
                str(repeats),
                "--steps",
                str(steps),
                "--nproc",
                "2",
                "--sides",
                sides,
                "--attn",
                "sdpa",
                "--config",
                "examples/sft/gemma4/gemma4-fineweb-lora.yaml",
                "--data",
                "competition/data/gemma-fineweb-1048576",
                "--data-rel",
                "competition/data/gemma-fineweb-1048576",
                "--work-root",
                f"/mnt/halo/bench/work/{tag}",
                "--out",
                f"/mnt/halo/bench/{tag}.json",
            ],
            check=False,
        ).returncode
        volume.commit()
        summary.append({"point": point, "returncode": code})
    return json.dumps(summary)


@app.function(image=image, gpu="H200:1", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def compare_qwen(
    base: str, seq: int = 4096, batch: int = 1, repeats: int = 1, steps: int = 3, tag: str = "qwen"
) -> int:
    """One H200: the Qwen3-4B comparison, which is the candidate opt-hf entry."""
    os.chdir("/workspace")
    volume.reload()
    code = subprocess.run(
        [
            "python",
            "competition/bench/compare_muse.py",
            "--base",
            base,
            "--seq",
            str(seq),
            "--batch",
            str(batch),
            "--repeats",
            str(repeats),
            "--steps",
            str(steps),
            "--nproc",
            "1",
            "--attn",
            "sdpa",
            "--config",
            "examples/sft/qwen3/qwen3-4b-fineweb-lora.yaml",
            "--data",
            "competition/data/qwen3-fineweb-1048576",
            "--data-rel",
            "competition/data/qwen3-fineweb-1048576",
            "--work-root",
            f"/mnt/halo/bench/{tag}-s{seq}-b{batch}",
            "--out",
            f"/mnt/halo/bench/{tag}-s{seq}-b{batch}.json",
        ],
        check=False,
    ).returncode
    volume.commit()
    return code


@app.function(image=image, gpu="H200:1", volumes={"/mnt/halo": volume}, timeout=12 * 3600)
def qwen_sweep(base: str, points: str, repeats: int = 3, steps: int = 4, sides: str = "both") -> str:
    """Every SEQ:BATCH point of the Qwen3-4B comparison on one H200, resumable."""
    os.chdir("/workspace")
    volume.reload()
    summary = []
    for point in points.split(","):
        seq, batch = (int(value) for value in point.split(":"))
        tag = f"qwen-s{seq}-b{batch}"
        code = subprocess.run(
            [
                "python",
                "competition/bench/compare_muse.py",
                "--base",
                base,
                "--seq",
                str(seq),
                "--batch",
                str(batch),
                "--repeats",
                str(repeats),
                "--steps",
                str(steps),
                "--nproc",
                "1",
                "--sides",
                sides,
                "--attn",
                "sdpa",
                "--config",
                "examples/sft/qwen3/qwen3-4b-fineweb-lora.yaml",
                "--data",
                "competition/data/qwen3-fineweb-1048576",
                "--data-rel",
                "competition/data/qwen3-fineweb-1048576",
                "--work-root",
                f"/mnt/halo/bench/work/{tag}",
                "--out",
                f"/mnt/halo/bench/{tag}.json",
            ],
            check=False,
        ).returncode
        volume.commit()
        summary.append({"point": point, "returncode": code})
    return json.dumps(summary)


@app.function(image=image, gpu="H200:1", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def inkling_parity(seq: int = 4096) -> dict:
    """Compare the family's own head transform with Inkling-2-Mini's hidden-state fused loss."""
    import numpy as np  # noqa: PLC0415 - Halo image dependency, absent on the Modal client
    import torch  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415
    from transformers import AutoConfig, AutoModelForImageTextToText  # noqa: PLC0415

    from halo.model_loading.liger.dispatch import apply_liger_kernel  # noqa: PLC0415
    from halo.model_loading.model_preparation import apply_family_patches  # noqa: PLC0415
    from halo.models.attention.gpt_oss_sinks import SinksPolicy  # noqa: PLC0415
    from halo.models.attention.selection import resolve_attn_implementation  # noqa: PLC0415

    os.chdir("/workspace")
    volume.reload()
    model_id = "thinkingmachines/Inkling-2-Mini"
    revision = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
    config = AutoConfig.from_pretrained(model_id, revision=revision)
    attn = resolve_attn_implementation(
        config, "sdpa", torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
    )
    apply_family_patches(config, attn)
    applied = apply_liger_kernel(config, {"fused_linear_cross_entropy": True})
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        revision=revision,
        config=config,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        ),
    )
    model.train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    ids = np.fromfile("competition/data/inkling-fineweb-1048576/000_00000.ds", dtype="<u4", count=seq)
    input_ids = torch.tensor(ids, dtype=torch.long, device="cuda").unsqueeze(0)
    labels = input_ids.clone()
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
    cosine = dot / max(native_sq**0.5 * fused_sq**0.5, 1e-30)
    result = {
        "seq": seq,
        "attention": attn,
        "applied": applied,
        "native_loss": float(native.loss.detach()),
        "fused_loss": float(fused.loss.detach()),
        "loss_abs_delta": abs(float(native.loss.detach()) - float(fused.loss.detach())),
        "native_peak_gb": native_peak,
        "fused_peak_gb": fused_peak,
        "gradient_cosine": cosine,
        "gradient_max_abs_delta": max_abs,
        "gradient_native_norm": native_sq**0.5,
        "gradient_fused_norm": fused_sq**0.5,
    }
    out = Path(f"/mnt/halo/bench/inkling-parity-{seq}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return result


@app.function(image=image, gpu="H200:1", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def reproduce_inkling(base: str, seq: int = 8192, repeats: int = 3) -> int:
    """Run the exact command in competition/submission.yaml from the checkout, with no resume path."""
    os.chdir("/workspace")
    volume.reload()
    command = [
        "python",
        "competition/bench/compare_muse.py",
        "--base",
        base,
        "--seq",
        str(seq),
        "--repeats",
        str(repeats),
        "--nproc",
        "1",
        "--attn",
        "sdpa",
        "--config",
        "examples/sft/inkling2/inkling2-mini-fineweb-lora.yaml",
        "--data",
        "competition/data/inkling-fineweb-1048576",
        "--data-rel",
        "competition/data/inkling-fineweb-1048576",
    ]
    print("RUN", " ".join(command), flush=True)  # noqa: T201 - Modal job log
    code = subprocess.run(command, check=False).returncode
    volume.commit()
    return code


@app.function(image=image, gpu="H200:1", volumes={"/mnt/halo": volume}, timeout=12 * 3600)
def inkling_sweep(
    base: str, points: str, repeats: int = 3, steps: int = 4, sides: str = "both", batch_override: int | None = None
) -> str:
    """Every SEQ:BATCH point of the Inkling-2-Mini comparison on one H200, resumable."""
    os.chdir("/workspace")
    volume.reload()
    summary = []
    for point in points.split(","):
        seq, batch = (int(value) for value in point.split(":"))
        tag = f"inkling-s{seq}-b{batch}"
        code = subprocess.run(
            [
                "python",
                "competition/bench/compare_muse.py",
                "--base",
                base,
                "--seq",
                str(seq),
                "--batch",
                str(batch),
                "--repeats",
                str(repeats),
                "--steps",
                str(steps),
                "--nproc",
                "1",
                "--sides",
                sides,
                "--attn",
                "sdpa",
                "--config",
                "examples/sft/inkling2/inkling2-mini-fineweb-lora.yaml",
                "--data",
                "competition/data/inkling-fineweb-1048576",
                "--data-rel",
                "competition/data/inkling-fineweb-1048576",
                "--work-root",
                f"/mnt/halo/bench/work/{tag}",
                "--out",
                f"/mnt/halo/bench/{tag}.json",
            ],
            check=False,
        ).returncode
        volume.commit()
        summary.append({"point": point, "returncode": code})
    return json.dumps(summary)


@app.function(image=image, gpu="B200:8", volumes={"/mnt/halo": volume}, timeout=8 * 3600)
def run_eight_b200(
    config: str,
    max_steps: int | None = None,
    max_length: int | None = None,
    attn: str | None = None,
    batch: int | None = None,
) -> int:
    return _run(config, 8, max_steps, max_length, attn, batch)


@app.function(image=image, gpu="B200:8", volumes={"/mnt/halo": volume}, timeout=12 * 3600)
def sweep_b200(
    config: str,
    baseline: str,
    seqs: str,
    repeats: int = 3,
    steps: int = 4,
    batch: int = 1,
    attn: str = "flash_attention_4",
) -> str:
    return sweep.local(
        config=config,
        baseline=baseline,
        seqs=seqs,
        repeats=repeats,
        steps=steps,
        batch=batch,
        attn=attn,
        hardware="b200",
    )


def _compare(base: str, seq: int, repeats: int, attn: str, batch: int, nproc: int = 8, steps: int = 4) -> int:
    os.chdir("/workspace")
    return subprocess.run(
        [
            "python",
            "competition/bench/compare_muse.py",
            "--base",
            base,
            "--seq",
            str(seq),
            "--repeats",
            str(repeats),
            "--steps",
            str(steps),
            "--nproc",
            str(nproc),
            "--attn",
            attn,
            "--batch",
            str(batch),
            "--work-root",
            f"/mnt/halo/bench/compare-s{seq}-b{batch}",
            "--out",
            f"/mnt/halo/bench/compare-s{seq}-b{batch}.json",
        ],
        check=False,
    ).returncode


@app.function(image=image, gpu="H200:8", volumes={"/mnt/halo": volume}, timeout=12 * 3600)
def compare_points(
    base: str,
    points: str,
    repeats: int = 3,
    steps: int = 4,
    attn: str = "flash_attention_3",
    sides: str = "both",
    tag: str = "point",
    nproc: int = 8,
) -> str:
    """Run the paired comparison at each ``SEQ:BATCH`` point, committing the volume after each one."""
    os.chdir("/workspace")
    volume.reload()
    summary = []
    for point in points.split(","):
        seq, batch = (int(value) for value in point.split(":"))
        out = Path(f"/mnt/halo/bench/{tag}-s{seq}-b{batch}.json")
        command = [
            "python",
            "competition/bench/compare_muse.py",
            "--base",
            base,
            "--seq",
            str(seq),
            "--batch",
            str(batch),
            "--repeats",
            str(repeats),
            "--steps",
            str(steps),
            "--nproc",
            str(nproc),
            "--attn",
            attn,
            "--sides",
            sides,
            "--work-root",
            f"/mnt/halo/bench/work/{tag}-s{seq}-b{batch}",
            "--out",
            str(out),
        ]
        print("RUN", " ".join(command), flush=True)  # noqa: T201 - Modal job log
        returncode = subprocess.run(command, check=False).returncode
        volume.commit()
        summary.append({"point": point, "returncode": returncode, "out": str(out)})
    return json.dumps(summary)


@app.function(image=image, gpu="H200:8", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def compare_h200(base: str, seq: int = 8192, repeats: int = 3, attn: str = "flash_attention_3", batch: int = 1) -> int:
    return _compare(base, seq, repeats, attn, batch)


@app.function(image=image, gpu="H200:1", volumes={"/mnt/halo": volume}, timeout=2 * 3600)
def compare_smoke(base: str, seq: int = 1024, repeats: int = 1, steps: int = 4, tag: str = "smoke") -> int:
    """One GPU, one point: proves the harness, the model load and the fused loss on cheap hardware."""
    os.chdir("/workspace")
    volume.reload()
    code = _compare(base, seq, repeats, "flash_attention_3", 1, 1, steps)
    volume.commit()
    return code


@app.function(image=image, gpu="H100:8", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def compare_h100(base: str, seq: int = 8192, repeats: int = 3, attn: str = "flash_attention_3", batch: int = 1) -> int:
    return _compare(base, seq, repeats, attn, batch)


@app.function(image=image, gpu="H100:8", volumes={"/mnt/halo": volume}, timeout=12 * 3600)
def sweep_h100(
    config: str,
    baseline: str,
    seqs: str,
    repeats: int = 3,
    steps: int = 4,
    batch: int = 1,
    attn: str = "flash_attention_3",
) -> str:
    return sweep.local(
        config=config,
        baseline=baseline,
        seqs=seqs,
        repeats=repeats,
        steps=steps,
        batch=batch,
        attn=attn,
        hardware="h100",
    )
