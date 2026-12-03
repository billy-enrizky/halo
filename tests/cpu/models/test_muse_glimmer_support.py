"""Muse Glimmer text-only output compatibility and Liger applier resolution."""

import inspect

import pytest
import torch
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerModelOutputWithPast

from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from tests.common.liger_appliers import liger_applier


def test_text_only_output_reports_no_image_hidden_states():
    apply_muse_glimmer_patches()
    output = MuseGlimmerModelOutputWithPast(
        last_hidden_state=torch.zeros(1, 2, 4),
        image_outputs=None,
    )
    assert output.image_hidden_states is None


def test_image_output_keeps_its_pooler_features():
    apply_muse_glimmer_patches()
    pooled = torch.ones(1, 3, 4)
    output = MuseGlimmerModelOutputWithPast(
        last_hidden_state=torch.zeros(1, 2, 4),
        image_outputs=type("ImageOutput", (), {"pooler_output": pooled})(),
    )
    assert output.image_hidden_states is pooled


def test_muse_glimmer_resolves_a_fused_loss_applier():
    """A run asking for the fused loss must reach an applier that takes the flag, or it trains unpatched."""
    applier = liger_applier("muse_glimmer")
    assert applier is not None
    assert "fused_linear_cross_entropy" in inspect.signature(applier).parameters


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
