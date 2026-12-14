"""CPU tests for the batch-metadata slice ported from Pranav Karra's opt-hf-sft branch.

These cover the host-side decisions only: scalar parsing, uniform varlen markers, uniform-causal eligibility,
valid-target index extraction, and the version-checked memo reads. The CUDA attach path and the graph capture
machinery are not covered because they need a GPU.
"""

from __future__ import annotations

import torch

from halo.trainers.cpu_batch_meta import (
    ALL_ATTENDED_MEMO_ATTR,
    VALID_TOKEN_IDX_ATTR,
    _cpu_scalar_int,
    _is_uniform_cu_seqlens_cpu,
    attach_cuda_batch_meta,
    extract_cpu_batch_meta,
    is_uniform_causal_batch_cpu,
    memoized_all_attended,
    memoized_valid_tokens,
)


def test_cpu_scalar_int_accepts_int_and_single_element_tensor():
    assert _cpu_scalar_int(3) == 3
    assert _cpu_scalar_int(torch.tensor(5)) == 5
    assert _cpu_scalar_int(True) is None
    assert _cpu_scalar_int(torch.tensor([1, 2])) is None
    assert _cpu_scalar_int(None) is None


def test_uniform_cu_seqlens_accepts_one_document_and_even_splits():
    assert _is_uniform_cu_seqlens_cpu(torch.tensor([0, 8]), 1, 8)
    assert _is_uniform_cu_seqlens_cpu(torch.tensor([0, 4, 8]), 2, 4)
    assert not _is_uniform_cu_seqlens_cpu(torch.tensor([0, 4, 9]), 2, 4)
    assert not _is_uniform_cu_seqlens_cpu(torch.tensor([0, 4]), 2, 4)
    assert not _is_uniform_cu_seqlens_cpu([0, 4, 8], 2, 4)


def test_uniform_causal_accepts_plain_and_marked_uniform_batches():
    ids = torch.zeros(2, 4, dtype=torch.long)
    assert is_uniform_causal_batch_cpu({"input_ids": ids}, None) is True
    pos = torch.arange(4).unsqueeze(0).expand(2, 4)
    assert is_uniform_causal_batch_cpu({"input_ids": ids, "position_ids": pos}, None) is True
    cu = torch.tensor([0, 4, 8])
    marked = {
        "input_ids": ids,
        "cu_seq_lens_q": cu,
        "cu_seq_lens_k": cu,
        "max_length_q": 4,
        "max_length_k": 4,
    }
    assert is_uniform_causal_batch_cpu(marked, None) is True
    one_doc = {
        "input_ids": torch.zeros(1, 4, dtype=torch.long),
        "cu_seq_lens_q": torch.tensor([0, 4]),
        "cu_seq_lens_k": torch.tensor([0, 4]),
        "max_length_q": 4,
        "max_length_k": 4,
    }
    assert is_uniform_causal_batch_cpu(one_doc, None) is True


def test_uniform_causal_rejects_every_dynamic_shape():
    ids = torch.zeros(2, 4, dtype=torch.long)
    mask = torch.ones(2, 4, dtype=torch.long)
    assert is_uniform_causal_batch_cpu({"input_ids": ids, "attention_mask": mask}, True) is True
    assert is_uniform_causal_batch_cpu({"input_ids": ids, "attention_mask": mask}, None) is False
    assert is_uniform_causal_batch_cpu({"input_ids": ids, "attention_mask": torch.ones(4)}, True) is False
    assert is_uniform_causal_batch_cpu({"input_ids": ids, "seq_idx": torch.zeros(2, 4)}, None) is False
    bad_pos = torch.arange(4).unsqueeze(0).expand(2, 4) + 1
    assert is_uniform_causal_batch_cpu({"input_ids": ids, "position_ids": bad_pos}, None) is False
    cu = torch.tensor([0, 4, 8])
    assert is_uniform_causal_batch_cpu(
        {"input_ids": ids, "cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": 5, "max_length_k": 4}, None
    ) is False
    assert is_uniform_causal_batch_cpu({"input_ids": torch.zeros(4)}, None) is None
    assert is_uniform_causal_batch_cpu({"input_ids": [[0, 1]]}, None) is None
    assert is_uniform_causal_batch_cpu({"input_ids": torch.zeros(0, 4)}, None) is False
    assert is_uniform_causal_batch_cpu({"input_ids": torch.zeros(2, 0)}, None) is False


def test_extract_returns_flags_and_shifted_valid_indices():
    ids = torch.zeros(1, 4, dtype=torch.long)
    mask = torch.ones(1, 4, dtype=torch.long)
    labels = torch.tensor([[-100, 5, -100, 7]])
    all_attended, uniform, idx, shifted_len = extract_cpu_batch_meta(
        {"input_ids": ids, "attention_mask": mask, "labels": labels}
    )
    assert all_attended is True
    assert uniform is True
    assert shifted_len == 3
    assert idx.tolist() == [0, 2]

    labels2 = torch.tensor([[-100, 1, 2], [-100, 3, -100]])
    all_attended2, uniform2, idx2, shifted_len2 = extract_cpu_batch_meta(
        {"input_ids": torch.zeros(2, 3, dtype=torch.long), "labels": labels2}
    )
    assert all_attended2 is None
    assert uniform2 is True
    assert shifted_len2 == 6
    assert idx2.tolist() == [0, 1, 3]


def test_extract_ignores_missing_or_short_inputs():
    assert extract_cpu_batch_meta("not a dict") == (None, None, None, 0)
    all_attended, uniform, idx, shifted_len = extract_cpu_batch_meta(
        {"input_ids": torch.zeros(1, 1, dtype=torch.long), "labels": torch.tensor([[-100]])}
    )
    assert idx is None and shifted_len == 0
    all_attended, uniform, idx, shifted_len = extract_cpu_batch_meta({"input_ids": torch.zeros(1, 2, dtype=torch.long)})
    assert idx is None and shifted_len == 0


def test_memos_require_the_unchanged_version():
    labels = torch.tensor([[-100, 5, 7]])
    setattr(labels, VALID_TOKEN_IDX_ATTR, (labels._version, torch.tensor([0, 1]), 2, 2))
    assert memoized_valid_tokens(labels, None) == 2
    assert memoized_valid_tokens(labels, (0, 2)) is None
    labels.add_(0)
    assert memoized_valid_tokens(labels, None) is None

    mask = torch.ones(1, 4, dtype=torch.long)
    assert memoized_all_attended(mask) is False
    setattr(mask, ALL_ATTENDED_MEMO_ATTR, (mask._version, True))
    assert memoized_all_attended(mask) is True
    mask.add_(0)
    assert memoized_all_attended(mask) is False


def test_attach_is_a_no_op_on_cpu_tensors():
    prepared = {
        "input_ids": torch.zeros(1, 4, dtype=torch.long),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "labels": torch.tensor([[-100, 5, 6]]),
    }
    attach_cuda_batch_meta(prepared, True, True, torch.tensor([0, 1]), 2)
    assert not hasattr(prepared["attention_mask"], ALL_ATTENDED_MEMO_ATTR)
    assert not hasattr(prepared["input_ids"], "_halo_uniform_causal")
    assert not hasattr(prepared["labels"], VALID_TOKEN_IDX_ATTR)
    attach_cuda_batch_meta(None, True, True, None, 0)
