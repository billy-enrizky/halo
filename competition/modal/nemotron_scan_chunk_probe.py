"""Probe the fused Nemotron Mamba scan across chunk sizes on one H200.

The official scan uses chunk 128. This captures the same mixer boundary the family patch sees, then
times ``fused_chunk_scan`` at chunk 64, 128 and 256 forward plus backward, and checks every output and
gradient against the fp32 grouped reference. It changes no production code.
"""

from __future__ import annotations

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
    "HALO_NEMOTRON_SCAN_TF32": "0",
}

app = modal.App("halo-nemotron-scan-chunk-probe")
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


def _rel_l2(a, b) -> float:
    import torch

    numerator = (a.float() - b.float()).pow(2).sum()
    denominator = b.float().pow(2).sum().clamp_min(1e-30)
    return float((numerator / denominator).sqrt())


@app.function(image=image, gpu="H200:1", timeout=3600)
def probe() -> dict:
    import torch
    from transformers import NemotronHConfig
    from transformers.models.nemotron_h import modeling_nemotron_h as modeling

    from halo.models.families import nemotron_h
    from halo.models.families.nemotron_h import apply_nemotron_h_patches
    from halo.kernels.nemotron_scan import fused_chunk_scan
    from tests.common.models import NEMOTRON_H_RELEASE_TEXT_CONFIG

    apply_nemotron_h_patches()
    # The reference is the same grouped body at a fixed chunk 128, with no length policy.
    nemotron_h._LONG_SCAN_FROM = 1 << 60
    device = torch.device("cuda")

    torch.manual_seed(1234)
    config = NemotronHConfig(**NEMOTRON_H_RELEASE_TEXT_CONFIG)
    config._attn_implementation = "sdpa"
    block = modeling.NemotronHBlock(config, layer_idx=0).to(device=device, dtype=torch.bfloat16).train()
    assert isinstance(block.mixer, modeling.NemotronHMamba2Mixer)
    with torch.no_grad():
        block.mixer.in_proj.weight.mul_(50.0)

    hidden_size = NEMOTRON_H_RELEASE_TEXT_CONFIG["hidden_size"]
    captured: dict = {}
    original_scan = modeling.mamba2_chunk_scan

    def capture(hidden_states, dt, A, B, C, **kwargs):
        captured.update(hidden_states=hidden_states.detach(), dt=dt.detach(), A=A.detach(), B=B.detach(), C=C.detach())
        captured["kwargs"] = {key: value for key, value in kwargs.items() if key != "initial_states"}
        captured["initial_states"] = kwargs.get("initial_states")
        return original_scan(hidden_states, dt, A, B, C, **kwargs)

    modeling.mamba2_chunk_scan = capture
    try:
        with torch.no_grad():
            block(torch.randn(1, 4096, hidden_size, device=device, dtype=torch.bfloat16))
    finally:
        modeling.mamba2_chunk_scan = original_scan

    A0 = captured["A"]
    kwargs = captured["kwargs"]
    kwargs["return_final_states"] = False
    initial_states = captured["initial_states"]

    # Reference tensors are reused for each sequence; only the length-dependent values are replaced.
    results = []
    for length in (1024, 2048, 4096, 8192, 16384, 32768):
        generator = torch.Generator(device=device).manual_seed(2026_1209 + length)
        source = {
            "hidden_states": torch.randn(
                1,
                length,
                captured["hidden_states"].shape[-2],
                captured["hidden_states"].shape[-1],
                generator=generator,
                device=device,
                dtype=torch.bfloat16,
            ),
            "dt": torch.randn(1, length, captured["dt"].shape[-1], generator=generator, device=device, dtype=torch.bfloat16),
            "B": torch.randn(1, length, captured["B"].shape[-2], captured["B"].shape[-1], generator=generator, device=device, dtype=torch.bfloat16),
            "C": torch.randn(1, length, captured["C"].shape[-2], captured["C"].shape[-1], generator=generator, device=device, dtype=torch.bfloat16),
        }

        def leaves():
            values = {key: value.detach().clone().requires_grad_(True) for key, value in source.items()}
            values["A"] = A0.detach().clone().requires_grad_(True)
            return values

        def run_fused(chunk: int, values: dict):
            out, _ = fused_chunk_scan(
                values["hidden_states"], values["dt"], values["A"], values["B"], values["C"],
                chunk_size=chunk, D=kwargs.get("D"), dt_bias=kwargs.get("dt_bias"),
                initial_states=initial_states, dt_softplus=kwargs["dt_softplus"],
                dt_limit=kwargs["dt_limit"], seq_idx=None, return_final_states=False,
            )
            out.float().pow(2).mean().backward()
            return out.detach(), {key: value.grad.detach() for key, value in values.items() if value.grad is not None}

        # One fp32 reference pass at the released chunk 128.
        ref_values = leaves()
        ref_out, _ = nemotron_h._grouped_chunk_scan(
            ref_values["hidden_states"], ref_values["dt"], ref_values["A"], ref_values["B"], ref_values["C"],
            chunk_size=128, D=kwargs.get("D"), dt_bias=kwargs.get("dt_bias"), initial_states=initial_states,
            dt_softplus=kwargs["dt_softplus"], dt_limit=kwargs["dt_limit"],
        )
        ref_out.float().pow(2).mean().backward()
        ref_grads = {key: value.grad.detach() for key, value in ref_values.items() if value.grad is not None}

        point = {"length": length, "chunks": {}}
        for chunk in (64, 128, 256):
            values = leaves()
            # Compile and warm the kernel.
            run_fused(chunk, values)
            for value in values.values():
                value.grad = None
            times = []
            peak = []
            for _ in range(5):
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize()
                start = time.perf_counter()
                out, grads = run_fused(chunk, values)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1e3)
                peak.append(torch.cuda.max_memory_allocated(device) / 2**30)
                for value in values.values():
                    value.grad = None
            point["chunks"][str(chunk)] = {
                "median_ms": statistics.median(times),
                "min_ms": min(times),
                "max_ms": max(times),
                "peak_gib": max(peak),
                "output_rel_l2": _rel_l2(out, ref_out),
                "grad_rel_l2": {key: _rel_l2(grads[key], ref_grads[key]) for key in sorted(grads)},
            }
        results.append(point)
        print("POINT", json.dumps(point), flush=True)

    return {
        "gpu": "H200:1",
        "model_boundary": "NemotronHBlock layer 0 Mamba mixer at release geometry",
        "reference": "_grouped_chunk_scan, chunk 128, HALO_NEMOTRON_SCAN_TF32=0",
        "results": results,
    }


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(probe.remote(), indent=2))
