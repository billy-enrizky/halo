"""Muse Glimmer compatibility patches for text-only training.

The released output classes expose ``image_hidden_states`` as a deprecated property that reads
``image_outputs.pooler_output``. A text-only batch has no image outputs, so the property raises.
Liger's Muse Glimmer fused forward reads that property, which makes text-only SFT fail after the
model has loaded.
"""

from __future__ import annotations

from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerCausalLMOutputWithPast,
    MuseGlimmerModelOutputWithPast,
)

_PATCHED_ATTR = "_halo_text_only_image_hidden_states"


def _image_hidden_states(self):
    return None if self.image_outputs is None else self.image_outputs.pooler_output


def apply_muse_glimmer_patches() -> None:
    """Make the deprecated image accessor safe for a text-only batch. Idempotent."""
    for output_class in (MuseGlimmerModelOutputWithPast, MuseGlimmerCausalLMOutputWithPast):
        if getattr(output_class, _PATCHED_ATTR, False):
            continue
        output_class.image_hidden_states = property(_image_hidden_states)
        setattr(output_class, _PATCHED_ATTR, True)
