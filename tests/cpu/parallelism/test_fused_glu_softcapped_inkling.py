#!/usr/bin/env python
"""Inkling 2's softcapped SwiGLU passes the fused-GLU gate, and only that module does.

The probe is behavioural: a module exposing two softcap bounds but computing another activation must stay eager, as
must the ACT2FN activations the other families carry. The CPU path of ``GluCombine`` is eager, so this pins the wiring;
``tests/gpu/kernels/test_fused_glu.py`` pins the Triton kernel.
"""

import torch
import torch.nn as nn
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU

from halo.kernels.fused_glu import (
    GluCombine,
    is_softcapped_silu_activation,
    resolve_fused_glu_mul,
    softcapped_silu_mul_eager,
)


class _Bound:
    def __init__(self, softcap: float) -> None:
        self.softcap = softcap


class _Decoy(nn.Module):
    gate_softcap = _Bound(4.0)
    up_softcap = _Bound(25.0)

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.silu(gate) * up


def _real_module() -> Inkling2SoftcappedSwiGLU:
    return Inkling2SoftcappedSwiGLU(Inkling2TextConfig(mlp_gate_softcap=4.0, mlp_up_softcap=25.0))


def test_real_inkling_module_resolves_to_its_kernel():
    module = _real_module()
    assert is_softcapped_silu_activation(module)
    assert resolve_fused_glu_mul(module) == GluCombine.softcapped_silu(4.0, 25.0)
    assert resolve_fused_glu_mul(module).name == "softcapped_silu"


def test_another_activation_behind_the_same_attributes_stays_eager():
    assert not is_softcapped_silu_activation(_Decoy())
    assert resolve_fused_glu_mul(_Decoy()) is None
    assert not is_softcapped_silu_activation(torch.nn.functional.silu)
    assert not is_softcapped_silu_activation("not-callable")


def test_the_capped_combine_matches_the_module_in_fp32():
    module = _real_module()
    gate = torch.randn(7, 64)
    up = torch.randn(7, 64)
    expected = module(gate, up)
    combine = GluCombine.softcapped_silu(4.0, 25.0)
    torch.testing.assert_close(combine(gate, up), expected, rtol=0, atol=0)
    torch.testing.assert_close(softcapped_silu_mul_eager(gate, up, 4.0, 25.0), expected, rtol=0, atol=0)


def test_the_capped_combine_reads_a_packed_gate_up_in_place():
    gate_up = torch.randn(5, 2 * 64)
    expected = softcapped_silu_mul_eager(gate_up[:, :64], gate_up[:, 64:], 4.0, 25.0)
    torch.testing.assert_close(GluCombine.softcapped_silu(4.0, 25.0).packed(gate_up), expected, rtol=0, atol=0)
