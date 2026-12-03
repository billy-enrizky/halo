#!/usr/bin/env python
"""Inkling 2's softcapped, truncated head through the hidden-state fused loss. Liger's kernel is Triton-only, so the
stand-in computes the same contraction on CPU."""

from __future__ import annotations

import inspect
import types

import pytest
import torch
import torch.nn.functional as F

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from tests.common.liger_appliers import liger_applier
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

SOFTCAP = 30.0
BATCH, SEQ = 2, 12


def _torch_fused_linear_cross_entropy(
    hidden,
    weight,
    target,
    bias=None,
    *,
    ignore_index=-100,
    reduction="mean",
    softcap=None,
    return_predicted_tokens=False,
    **_,
):
    logits = F.linear(hidden, weight, bias).float()
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    loss = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction=reduction)
    predicted = None
    if return_predicted_tokens:
        predicted = logits.argmax(-1).masked_fill(target == ignore_index, -1)
    return types.SimpleNamespace(loss=loss, predicted_tokens=predicted)


def _family(family: str):
    spec = next(spec for spec in LIGER_FAMILY_SPECS if family.split("_text")[0] in spec.model_types)
    model = tiny_family_model(
        TINY_MOE_VLM_FAMILIES[family] if family == "inkling2_loop" else TINY_MOE_FAMILIES[family],
        overrides={"final_logit_softcapping": SOFTCAP},
    ).float()
    return model, spec


def _ids(model) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(3, model.config.get_text_config().vocab_size, (BATCH, SEQ), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    return input_ids, labels


def _grads(model) -> dict[str, torch.Tensor]:
    return {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is not None
    }


@pytest.mark.parametrize("family", ["inkling2_text", "inkling2_loop_text", "inkling2_loop"])
def test_the_applier_offers_the_fused_loss_and_the_forward_reproduces_the_native_head(family, monkeypatch):
    model, spec = _family(family)
    names = set(inspect.signature(liger_applier(spec.model_types[0])).parameters) - {"model"}
    assert "fused_linear_cross_entropy" in names

    input_ids, labels = _ids(model)
    native = type(model).forward(model, input_ids=input_ids, labels=labels, use_cache=False)
    assert native.logits.dtype == torch.float32

    monkeypatch.setattr(cross_entropy, "liger_fused_linear_cross_entropy", _torch_fused_linear_cross_entropy)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    model.train()
    fused = model(input_ids=input_ids, labels=labels, use_cache=False, return_token_accuracy=True)
    assert fused.logits is None
    torch.testing.assert_close(fused.loss, native.loss, rtol=1e-6, atol=1e-6)
    expected_accuracy = (native.logits[:, :-1].argmax(-1)[labels[:, 1:] != -100] == labels[:, 1:][labels[:, 1:] != -100]).float().mean()
    torch.testing.assert_close(fused.token_accuracy, expected_accuracy)

    native.loss.backward()
    native_grads = _grads(model)
    model.zero_grad(set_to_none=True)
    fused = model(input_ids=input_ids, labels=labels, use_cache=False)
    fused.loss.backward()
    fused_grads = _grads(model)
    assert set(native_grads) == set(fused_grads)
    for name in native_grads:
        torch.testing.assert_close(fused_grads[name], native_grads[name], rtol=2e-2, atol=2e-3)


def test_unfused_logits_are_the_family_head_exactly(family="inkling2_loop_text"):
    model, spec = _family(family)
    input_ids, _ = _ids(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, use_cache=False)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    with torch.no_grad():
        unfused = model(input_ids=input_ids, use_cache=False, skip_logits=False)
    assert unfused.loss is None
    torch.testing.assert_close(unfused.logits, native.logits, rtol=0, atol=0)


def test_num_items_in_batch_matches_the_native_normalizer(monkeypatch):
    model, spec = _family("inkling2_loop_text")
    input_ids, labels = _ids(model)
    count = int((labels[:, 1:] != -100).sum())
    with torch.no_grad():
        native = type(model).forward(
            model, input_ids=input_ids, labels=labels, use_cache=False, num_items_in_batch=count
        )
    monkeypatch.setattr(cross_entropy, "liger_fused_linear_cross_entropy", _torch_fused_linear_cross_entropy)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    fused = model(input_ids=input_ids, labels=labels, use_cache=False, num_items_in_batch=count)
    torch.testing.assert_close(fused.loss, native.loss, rtol=1e-6, atol=1e-6)


def test_the_transformed_fused_head_keeps_only_the_unpadded_vocabulary(monkeypatch):
    model, _ = _family("inkling2_loop_text")
    hidden = torch.randn(7, model.lm_head.in_features, generator=torch.Generator().manual_seed(2))
    targets = torch.randint(0, model.lm_head.out_features // 2, (7,))
    transform = cross_entropy.HeadTransform(vocab_size=model.lm_head.out_features // 2)
    monkeypatch.setattr(cross_entropy, "liger_fused_linear_cross_entropy", _torch_fused_linear_cross_entropy)
    loss, _ = cross_entropy.fused_head_ce_sum(model.lm_head, transform, hidden, targets)
    expected = F.cross_entropy(
        model.lm_head(hidden)[:, : transform.vocab_size].float(), targets, reduction="sum"
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert model.lm_head.weight.grad[transform.vocab_size :].abs().sum() == 0
    assert model.lm_head.weight.grad[: transform.vocab_size].abs().sum() > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
