"""The Muse comparison can isolate the fused head by changing only the base recipe."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("compare_muse", ROOT / "competition/bench/compare_muse.py")
compare_muse = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(compare_muse)


def _capture(monkeypatch, tmp_path: Path, side: str, base_config: str | None) -> list[str]:
    commands: list[list[str]] = []

    def fake_run(command, **kwargs):
        commands.append(list(command))
        handle = kwargs["stdout"]
        handle.write("{'step_time_seconds': '1.0', 'peak_allocated_gb': '1.0'}\n")
        handle.flush()
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(compare_muse.subprocess, "run", fake_run)
    tree = tmp_path / "tree"
    tree.mkdir()
    compare_muse.run_launch(
        tree,
        seq=4096,
        steps=1,
        batch=1,
        side=side,
        repeat=1,
        work_root=tmp_path,
        attn="flash_attention_3",
        nproc=1,
        config="examples/sft/muse/muse-glimmer-fineweb-lora.yaml",
        base_config=base_config,
    )
    return commands[0]


def test_fused_only_base_uses_the_alternate_recipe_and_keeps_liger(monkeypatch, tmp_path):
    command = _capture(monkeypatch, tmp_path, "base", "examples/sft/muse/muse-glimmer-fineweb-lora-fused-off.yaml")
    assert "examples/sft/muse/muse-glimmer-fineweb-lora-fused-off.yaml" in command
    assert "--use_liger_kernel=false" not in command


def test_default_base_still_disables_the_whole_liger_stack(monkeypatch, tmp_path):
    command = _capture(monkeypatch, tmp_path, "base", None)
    assert "examples/sft/muse/muse-glimmer-fineweb-lora.yaml" in command
    assert "--use_liger_kernel=false" in command


def test_head_uses_the_candidate_recipe(monkeypatch, tmp_path):
    command = _capture(monkeypatch, tmp_path, "head", "examples/sft/muse/muse-glimmer-fineweb-lora-fused-off.yaml")
    assert "examples/sft/muse/muse-glimmer-fineweb-lora.yaml" in command
    assert "examples/sft/muse/muse-glimmer-fineweb-lora-fused-off.yaml" not in command
