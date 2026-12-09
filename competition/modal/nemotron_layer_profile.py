"""Profile one Nemotron Mamba block at the official long shapes on one H200.

The block runs the submitted family patch, reentrant gradient checkpointing and the fused scan. The
output is a torch.profiler table sorted by device time plus the named ``nemotron.scan`` region, so the
next lever is chosen from measured kernels rather than from the pre-fusion profile.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
ENV = {
    "PYTHONPATH": "/workspace",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "TOKENIZERS_PARALLELISM": "false",
}

app = modal.App("halo-nemotron-layer-profile")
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
def profile() -> dict:
    import torch
    from torch.profiler import ProfilerActivity, profile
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

    results = {}
    for length in (8192, 16384, 32768):
        hidden = torch.randn(
            1, length, NEMOTRON_H_RELEASE_TEXT_CONFIG["hidden_size"], device=device, dtype=torch.bfloat16
        ).requires_grad_(True)
        # Warm every lazy kernel before the recorded region.
        for _ in range(2):
            block.zero_grad(set_to_none=True)
            block(hidden).float().pow(2).mean().backward()
            hidden.grad = None
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
            for _ in range(3):
                block.zero_grad(set_to_none=True)
                block(hidden).float().pow(2).mean().backward()
                hidden.grad = None
            torch.cuda.synchronize()
        table = prof.key_averages().table(sort_by="device_time_total", row_limit=60)
        events = []
        for event in prof.key_averages():
            device_time = getattr(event, "device_time_total", 0.0)
            if device_time:
                events.append(
                    {
                        "key": event.key,
                        "device_time_total_us": device_time,
                        "count": event.count,
                        "self_device_time_total_us": getattr(event, "self_device_time_total", 0.0),
                    }
                )
        events.sort(key=lambda item: item["device_time_total_us"], reverse=True)
        results[str(length)] = {"table": table, "top": events[:30]}
        print(f"LENGTH {length}\n{table}", flush=True)
    return {"gpu": "H200:1", "block": "NemotronHBlock layer 0 at release geometry", "results": results}


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(profile.remote(), indent=2))
