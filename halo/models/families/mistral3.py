"""Fused-loss forward for the ``mistral3`` multimodal wrapper (Mistral Small 4).

The wrapper's own head projects the text tower's hidden states and then runs cross entropy, so Liger's fused loss
patches ``Mistral4ForCausalLM.forward``, a class the wrapper never instantiates. Halo's Liger dispatch therefore
forces the fused loss off for a ``mistral3`` checkpoint. This patch replaces the wrapper's forward with one that
scores the same hidden states through ``LigerForCausalLMLoss`` when labels are present, so a text-only SFT run
removes the ``[tokens, 131072]`` logits plane without changing the tower or the image path.
"""

from __future__ import annotations

import torch
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.models.mistral3.modeling_mistral3 import Mistral3ForConditionalGeneration

_PATCHED_ATTR = "_halo_mistral3_fused_forward"


def _fused_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    pixel_values: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.FloatTensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    image_sizes: torch.Tensor | None = None,
    mm_encoder_outputs: dict | None = None,
    skip_logits: bool | None = None,
    **kwargs,
):
    # The stock forward is wrapped by ``deprecate_kwarg("past_key_values", "cache")``; a caller that still uses the
    # legacy name reaches the backbone under the name it accepts.
    if cache is None and kwargs.get("past_key_values") is not None:
        cache = kwargs.pop("past_key_values")
    shift_labels = kwargs.pop("shift_labels", None)
    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        image_sizes=image_sizes,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )
    hidden_states = outputs[0]
    if isinstance(logits_to_keep, int):
        if logits_to_keep > 0:
            hidden_states = hidden_states[:, -logits_to_keep:, :]
    else:
        hidden_states = hidden_states[:, logits_to_keep, :]
    if skip_logits is None:
        skip_logits = self.training and (labels is not None or shift_labels is not None)
    loss = logits = token_accuracy = None
    if skip_logits:
        result = LigerForCausalLMLoss(
            hidden_states=hidden_states,
            lm_head_weight=self.lm_head.weight,
            labels=labels,
            shift_labels=shift_labels,
            hidden_size=self.config.text_config.hidden_size,
            **kwargs,
        )
        loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    else:
        logits = self.lm_head(hidden_states)
        if labels is not None or shift_labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                shift_labels=shift_labels,
                vocab_size=self.config.text_config.vocab_size,
                **kwargs,
            )
    return LigerMoeCausalLMOutputWithPast(
        loss=loss,
        aux_loss=None,
        token_accuracy=token_accuracy,
        logits=logits,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        router_logits=getattr(outputs, "router_logits", None),
    )


def apply_mistral3_patches() -> None:
    """Replace the wrapper's forward with the fused one. Idempotent."""
    if getattr(Mistral3ForConditionalGeneration, _PATCHED_ATTR, False):
        return
    Mistral3ForConditionalGeneration.forward = _fused_forward
    setattr(Mistral3ForConditionalGeneration, _PATCHED_ATTR, True)
