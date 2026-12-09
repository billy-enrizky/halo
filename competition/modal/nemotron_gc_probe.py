"""Measure reentrant gradient checkpointing on and off for one Nemotron Mamba block.

It is a memory-for-time probe at the official batch-1 shapes: the same block, weights, fused scan and
inputs, with checkpointing off only in the second arm. The output decides whether a shape-aware GC
policy can raise the short and medium batch-1 points without touching the max-batch points.
"""

from __future__ import annotations

import functools
import json
import statistics
import time
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
ENV = {
    "PYTHONPATH": "/workspace",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "TOKENIZERS_PARALLELISM": "false",
}

app = modal.App("halo-nemotron-gc-probe")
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


@app.function(image=image, gpu="H200:1", timeout=3600)
def probe() -> dict:
    import torch
    from torch.utils.checkpoint import checkpoint
    from transformers import NemotronHConfig
    from transformers.models.nemotron_h import modeling_nemotron_h as modeling

    from halo.models.families.nemotron_h import apply_nemotron_h_patches
    from tests.common.models import NEMOTRON_H_RELEASE_TEXT_CONFIG

    apply_nemotron_h_patches()
    device = torch.device("cuda")
    torch.manual_seed(1234)
    config = NemotronHConfig(**NEMOTRON_H_RELEASE_TEXT_CONFIG)
    config._attn_implementation = "sdpa"
    block = modeling.NemotronHBlock(config, layer_idx=0).to(device=device, dtype=torch.bfloat16).train()
    with torch.no_grad():
        block.mixer.in_proj.weight.mul_(50.0)

    def run(hidden, checkpointing: bool):
        block.gradient_checkpointing = checkpointing
        block._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=True) if checkpointing else None
        block.zero_grad(set_to_none=True)
        loss = block(hidden).float().pow(2).mean()
        loss.backward()
        hidden.grad = None

    results = []
    for length in (1024, 2048, 4096, 8192, 16384):
        hidden = torch.randn(
            1, length, NEMOTRON_H_RELEASE_TEXT_CONFIG["hidden_size"], device=device, dtype=torch.bfloat16
        ).requires_grad_(True)
        arms = {}
        for name, checkpointing in (("gc_on", True), ("gc_off", False)):
            try:
                for _ in range(2):
                    run(hidden, checkpointing)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
                times = []
                for _ in range(5):
                    start = time.perf_counter()
                    run(hidden, checkpointing)
                    torch.cuda.synchronize()
                    times.append((time.perf_counter() - start) * 1e3)
                arms[name] = {
                    "median_ms": statistics.median(times),
                    "min_ms": min(times),
                    "max_ms": max(times),
                    "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                }
            except torch.OutOfMemoryError as error:
                arms[name] = {"error": type(error).__name__, "message": str(error)[:300]}
                torch.cuda.empty_cache()
        speedup = None
        if "median_ms" in arms.get("gc_on", {}) and "median_ms" in arms.get("gc_off", {}):
            speedup = arms["gc_on"]["median_ms"] / arms["gc_off"]["median_ms"]
        point = {"length": length, "arms": arms, "off_speedup": speedup}
        results.append(point)
        print("POINT", json.dumps(point), flush=True)
    return {"gpu": "H200:1", "block": "NemotronHBlock layer 0, release geometry", "results": results}


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(probe.remote(), indent=2))
