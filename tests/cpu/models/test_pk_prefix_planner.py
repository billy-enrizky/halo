"""Unit tests for the single-GPU adaptive checkpointing planner ported from Pranav Karra's opt-hf-sft branch.

The planner picks the smallest checkpointed leading prefix whose predicted peak fits the device budget.
These tests exercise the pure planning math on synthetic ``StepMemory`` values; the callback that applies
the policy to a real model needs a GPU step and is not covered here.
"""

from __future__ import annotations

import pytest

from halo.models.gradient_checkpointing_plan import (
    StepMemory,
    adaptive_single_gpu_budget_bytes,
    predict_prefix_peak,
    resolve_prefix_checkpoint_count,
)

STEP = StepMemory(
    peak=100,
    head_phase_peak=120,
    backward_peak=90,
    layer_recompute_bytes=10,
    layer_input_bytes=4,
    reserved_peak=110,
    non_torch_bytes=5,
)
LAYERS = 4


def test_prefix_peak_is_monotone_non_increasing():
    peaks = [predict_prefix_peak(STEP, LAYERS, p) for p in range(LAYERS + 1)]
    assert peaks == [144, 138, 132, 126, 120]
    assert all(a >= b for a, b in zip(peaks, peaks[1:]))


def test_resolve_picks_the_smallest_prefix_that_fits():
    checkpointed, predicted = resolve_prefix_checkpoint_count(STEP, LAYERS, 130)
    assert checkpointed == 3
    assert predicted == 126


def test_a_budget_above_every_relaxed_peak_checkpoints_nothing():
    assert resolve_prefix_checkpoint_count(STEP, LAYERS, 200) == (0, 144)


def test_a_budget_below_full_checkpointing_returns_full_and_its_prediction():
    checkpointed, predicted = resolve_prefix_checkpoint_count(STEP, LAYERS, 50)
    assert checkpointed == LAYERS
    assert predicted == 120


def test_adaptive_budget_uses_ninety_percent_on_large_devices_and_eighty_eight_below():
    large = int(140 * 2**30)
    small = 96 * 2**30
    large_budget = adaptive_single_gpu_budget_bytes(STEP, large)
    small_budget = adaptive_single_gpu_budget_bytes(STEP, small)
    assert large_budget == (int(large * 0.90) - STEP.non_torch_bytes) * STEP.peak // max(STEP.reserved_peak, STEP.peak)
    assert small_budget == (int(small * 0.88) - STEP.non_torch_bytes) * STEP.peak // max(STEP.reserved_peak, STEP.peak)
    assert large_budget > small_budget


def test_callback_and_builder_import_and_start_inert(monkeypatch):
    import types

    import torch

    from halo.callbacks.gradient_checkpointing_plan import (
        AdaptiveSingleGpuCheckpointingCallback,
        MemoryReader,
        build_single_gpu_adaptive_checkpointing_callback,
    )

    fake = MemoryReader(
        allocated=lambda: 0,
        peak=lambda: 0,
        reserved_peak=lambda: 0,
        reset_peak=lambda: None,
        non_torch=lambda: 0,
    )
    callback = AdaptiveSingleGpuCheckpointingCallback(
        num_layers=LAYERS, max_tokens=1024, total_device_bytes=96 * 2**30, reader=fake
    )
    assert callback.checkpointed_layers is None
    assert callback.recompute_gu_layers == 0

    monkeypatch.setenv("HALO_ADAPTIVE_SINGLE_GPU_GC", "1")
    built = build_single_gpu_adaptive_checkpointing_callback(
        training_config=types.SimpleNamespace(gradient_checkpointing=True),
        model=None,
        parallelism_config=types.SimpleNamespace(world_size=1),
        trainer_cls=object,
    )
    if torch.cuda.is_available():
        assert built is None or isinstance(built, AdaptiveSingleGpuCheckpointingCallback)
    else:
        assert built is None
