"""Muse Glimmer text-only output compatibility."""

import torch
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerModelOutputWithPast

from halo.models.families.muse_glimmer import apply_muse_glimmer_patches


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
