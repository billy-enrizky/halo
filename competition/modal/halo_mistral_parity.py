"""Native-versus-fused gradient parity for the ``mistral3`` wrapper on one H200.

The wrapper patch is the same code path on Mistral Small 3.1 24B and Mistral Small 4 119B. The 24B
checkpoint fits one H200, so this probe can run both forwards and both backwards in one process and
compare the LoRA gradients directly. The 119B checkpoint's loss parity is measured separately in the
full sweep; this probe closes the gradient-parity gap on the same wrapper architecture.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL_ID = "mistralai/Mistral-Small-3.1-24B-Instruct-2503"
REVISION = "6422280d08bb8453a133c022ef110d6fdef41559"
ENV = {
    "PYTHONPATH": "/workspace",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "TOKENIZERS_PARALLELISM": "false",
}
app = modal.App("halo-mistral-parity")
if modal.is_local():
    local_repo = Path(__file__).resolve().parents[2]
    image = (
        modal.Image.from_registry(IMAGE)
        .entrypoint([])
        .env(ENV)
        .add_local_dir(
            str(local_repo),
            remote_path="/workspace",
            ignore=["checkpoints", "__pycache__", ".pytest_cache", "profiles", ".git"],
        )
    )
else:
    image = modal.Image.from_registry(IMAGE).entrypoint([]).env(ENV)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
secret = modal.Secret.from_name("hf-token-cleanroom-1207")


def _grads(model) -> dict:
    return {
        name: parameter.grad.detach().float().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is not None
    }


@app.function(image=image, gpu="H200:1", volumes={"/mnt/halo": volume}, secrets=[secret], timeout=2 * 3600)
def parity(seq: int = 1024) -> dict:
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForImageTextToText

    from halo.model_loading.liger.dispatch import apply_liger_kernel
    from halo.model_loading.model_preparation import apply_family_patches

    os.chdir("/workspace")
    volume.reload()
    config = AutoConfig.from_pretrained(MODEL_ID, revision=REVISION)
    apply_family_patches(config, "sdpa")
    apply_liger_kernel(config, {"fused_linear_cross_entropy": True})
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        config=config,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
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
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )
    model.train()
    model.config.use_cache = False
    ids = np.fromfile(
        "competition/data/mistral-fineweb-1048576/00000_00000_doc_shuffled.ds",
        dtype="<u4",
        count=seq,
    )
    input_ids = torch.tensor(ids, dtype=torch.long, device="cuda").unsqueeze(0)
    labels = input_ids.clone()
    attention_mask = torch.ones_like(input_ids)

    torch.cuda.reset_peak_memory_stats()
    native = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, skip_logits=False)
    native.loss.backward()
    native_grads = _grads(model)
    native_peak = torch.cuda.max_memory_allocated() / 2**30
    model.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()
    fused = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, skip_logits=True)
    fused.loss.backward()
    fused_grads = _grads(model)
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
        "model_id": MODEL_ID,
        "revision": REVISION,
        "seq": seq,
        "trainable_tensors": len(native_grads),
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
    out = Path(f"/mnt/halo/bench/mistral-parity-{seq}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return result


@app.local_entrypoint()
def main(seq: int = 1024) -> None:
    print("PARITY", json.dumps(parity.remote(seq), sort_keys=True), flush=True)
