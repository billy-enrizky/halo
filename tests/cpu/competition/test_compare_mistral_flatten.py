"""The Mistral comparison discards the compile warm-up the reference kit discards."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("compare_mistral", ROOT / "competition/bench/compare_mistral.py")
compare_mistral = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(compare_mistral)


def _payload(base: list[float | None], head: list[float | None]) -> dict:
    results = []
    for side, values in (("base", base), ("head", head)):
        for repeat, value in enumerate(values, start=1):
            results.append(
                {
                    "side": side,
                    "repeat": repeat,
                    "step_time_seconds": value,
                    "status": "ok" if value is not None else "oom",
                }
            )
    return {"results": results}


def test_three_launches_discard_the_compile_warmup():
    payload = _payload([10.9575, 5.4425, 5.655], [5.3075, 5.1975, 5.15])
    assert compare_mistral.flatten(payload) == pytest.approx((5.54875, 5.17375))


def test_two_launches_keep_both():
    payload = _payload([5.4425, 5.655], [5.1975, 5.15])
    assert compare_mistral.flatten(payload) == pytest.approx((5.54875, 5.17375))


def test_oom_side_returns_none():
    payload = _payload([None, None, None], [9.69, 9.70, 9.69])
    assert compare_mistral.flatten(payload) is None
