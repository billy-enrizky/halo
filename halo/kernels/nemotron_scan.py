"""Fused Triton chunk scan for Nemotron-H, vendored from mamba-ssm 2.3.2.post1 (Apache 2.0).

The mixer's own fused path is pinned off in the family patch because it reads ``in_proj``/``out_proj`` past their
LoRA adapters and refuses ``seq_idx``. At the grouped-scan boundary those tensors are already outside, so the
vendored Triton SSD scan can be called directly. The reference pure-PyTorch body stays available with
``HALO_NEMOTRON_FUSED_SCAN=0``.
"""

from __future__ import annotations

import torch

from halo.kernels.mamba_ssm.ssd_combined import mamba_chunk_scan_combined


def fused_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    seq_idx: torch.Tensor | None = None,
    return_final_states: bool = False,
):
    """Return ``(output, final_state)`` like the reference grouped scan, with ``final_state`` None unless asked."""
    result = mamba_chunk_scan_combined(
        hidden_states,
        dt,
        A,
        B,
        C,
        chunk_size,
        D=D,
        dt_bias=dt_bias,
        initial_states=initial_states,
        seq_idx=seq_idx,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        return_final_states=return_final_states,
    )
    if return_final_states:
        return result
    return result, None
