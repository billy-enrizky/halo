"""Muse Glimmer text-only output compatibility.

The released ``image_hidden_states`` property reads ``image_outputs.pooler_output``, which a text-only
batch lacks; Liger's fused forward reads it.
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
