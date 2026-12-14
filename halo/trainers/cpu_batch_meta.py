"""CPU-side batch metadata for single-GPU CUDA-graph capture, ported from Pranav Karra's opt-hf-sft branch.

The host computes the all-attended flag, the uniform-causal flag and the shifted valid-target indices before the
H2D transfer, so a capture path can decide eligibility and compact the head without a device sync.

Ported from ``halo/trainers/single_gpu_sft.py`` and ``halo/models/cuda_graph_backbone.py`` on
https://github.com/Pranav-Karra-3301/halo (branch ``opt-hf-sft``), upstream commits ``767c70e0``, ``298611bf``,
``d932d235``, under the Halo Apache-2.0 license. Nothing calls this module in this branch: the CUDA-graph capture
machinery and the trainer wiring were not ported.
"""

from __future__ import annotations

import torch

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, shift_labels_left

# Memo attributes. The strings match the ones his branch uses; ``_halo_all_attended`` is defined in his
# ``halo/models/attention/backend_setup.py``, which this branch does not carry.
VALID_TOKEN_IDX_ATTR = "_halo_valid_token_idx"
_UNIFORM_CAUSAL_MEMO_ATTR = "_halo_uniform_causal"
ALL_ATTENDED_MEMO_ATTR = "_halo_all_attended"


def _cpu_scalar_int(value) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.numel() == 1:
        return int(value.item())
    return None


def _is_uniform_cu_seqlens_cpu(cu, bsz: int, seq_len: int) -> bool:
    if not isinstance(cu, torch.Tensor) or cu.device.type != "cpu" or cu.ndim != 1 or cu.numel() != bsz + 1:
        return False
    if bsz == 1:
        return int(cu[0]) == 0 and int(cu[1]) == seq_len
    expected = torch.arange(0, (bsz + 1) * seq_len, seq_len, dtype=cu.dtype)
    return bool((cu == expected).all())


def is_uniform_causal_batch_cpu(inputs: dict, all_attended: bool | None) -> bool | None:
    """True when a CPU batch represents uniform unpadded single-document rows of length ``S`` (even if the collator
    attached one-document varlen markers), else False; ``None`` when ``input_ids`` is not on CPU."""
    input_ids = inputs.get("input_ids")
    if not isinstance(input_ids, torch.Tensor) or input_ids.device.type != "cpu" or input_ids.ndim != 2:
        return None
    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if bsz < 1 or seq_len < 1:
        return False
    mask = inputs.get("attention_mask")
    if mask is not None and (all_attended is not True or tuple(mask.shape) != (bsz, seq_len)):
        return False
    if inputs.get("seq_idx") is not None:
        return False
    pos = inputs.get("position_ids")
    if pos is not None:
        if not isinstance(pos, torch.Tensor) or pos.device.type != "cpu" or tuple(pos.shape) != (bsz, seq_len):
            return False
        expected_pos = torch.arange(seq_len, dtype=pos.dtype).unsqueeze(0)
        if not bool((pos == expected_pos).all()):
            return False
    cu_q = inputs.get("cu_seq_lens_q")
    cu_k = inputs.get("cu_seq_lens_k")
    max_q = inputs.get("max_length_q")
    max_k = inputs.get("max_length_k")
    if cu_q is not None or cu_k is not None or max_q is not None or max_k is not None:
        if _cpu_scalar_int(max_q) != seq_len or _cpu_scalar_int(max_k) != seq_len:
            return False
        if not _is_uniform_cu_seqlens_cpu(cu_q, bsz, seq_len):
            return False
        if cu_k is not cu_q and not _is_uniform_cu_seqlens_cpu(cu_k, bsz, seq_len):
            return False
    return True


def extract_cpu_batch_meta(inputs) -> tuple[bool | None, bool | None, torch.Tensor | None, int]:
    """Compute the all-attended flag, the uniform-causal flag and the shifted valid-target indices on CPU before the
    H2D transfer (zero CUDA sync)."""
    if not isinstance(inputs, dict):
        return None, None, None, 0
    all_attended: bool | None = None
    mask = inputs.get("attention_mask")
    if isinstance(mask, torch.Tensor) and mask.device.type == "cpu" and mask.ndim == 2:
        all_attended = bool(mask.all())
    uniform_causal = is_uniform_causal_batch_cpu(inputs, all_attended)
    valid_idx_cpu: torch.Tensor | None = None
    shifted_len = 0
    cpu_labels = inputs.get("labels")
    if (
        isinstance(cpu_labels, torch.Tensor)
        and cpu_labels.device.type == "cpu"
        and cpu_labels.ndim == 2
        and cpu_labels.shape[1] >= 2
    ):
        shifted = cpu_labels[0, 1:] if cpu_labels.shape[0] == 1 else shift_labels_left(cpu_labels).reshape(-1)
        shifted_len = int(shifted.numel())
        valid_idx_cpu = torch.nonzero(shifted != LABEL_IGNORE_INDEX, as_tuple=False).reshape(-1)
    return all_attended, uniform_causal, valid_idx_cpu, shifted_len


def attach_cuda_batch_meta(
    prepared,
    all_attended: bool | None,
    uniform_causal: bool | None,
    valid_idx_cpu: torch.Tensor | None,
    shifted_len: int,
) -> None:
    """Attach the host-computed flags to the CUDA tensors that need them. A no-op on CPU tensors."""
    if not isinstance(prepared, dict):
        return
    if all_attended is not None:
        cuda_mask = prepared.get("attention_mask")
        if isinstance(cuda_mask, torch.Tensor) and cuda_mask.is_cuda and not cuda_mask.is_inference():
            setattr(cuda_mask, ALL_ATTENDED_MEMO_ATTR, (cuda_mask._version, all_attended))
    if uniform_causal is not None:
        cuda_ids = prepared.get("input_ids")
        if isinstance(cuda_ids, torch.Tensor) and cuda_ids.is_cuda and not cuda_ids.is_inference():
            setattr(cuda_ids, _UNIFORM_CAUSAL_MEMO_ATTR, (cuda_ids._version, uniform_causal))
    if valid_idx_cpu is not None:
        cuda_labels = prepared.get("labels")
        if isinstance(cuda_labels, torch.Tensor) and cuda_labels.is_cuda and not cuda_labels.is_inference():
            valid_idx_cuda = valid_idx_cpu.to(device=cuda_labels.device, non_blocking=True)
            setattr(
                cuda_labels,
                VALID_TOKEN_IDX_ATTR,
                (cuda_labels._version, valid_idx_cuda, int(valid_idx_cpu.numel()), shifted_len),
            )


def memoized_valid_tokens(labels: torch.Tensor, cp_shard: tuple[int, int] | None) -> int | None:
    if cp_shard is not None:
        return None
    memo = getattr(labels, VALID_TOKEN_IDX_ATTR, None)
    if memo is not None and memo[0] == labels._version:
        return int(memo[2])
    return None


def memoized_all_attended(attention_mask: torch.Tensor) -> bool:
    memo = getattr(attention_mask, ALL_ATTENDED_MEMO_ATTR, None)
    return memo is not None and memo[0] == attention_mask._version and bool(memo[1])
