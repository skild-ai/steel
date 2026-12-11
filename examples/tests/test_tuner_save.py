# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""`shelf tune` Save as preserves a preset's own check arguments."""

from __future__ import annotations

import shutil
import tomllib
from pathlib import Path

from common import cli, modes, presets

SHELF = Path(__file__).parents[1] / "shelf"


def _copy_example(tmp_path: Path, rel: str) -> Path:
    src = SHELF / rel
    dst = tmp_path / src.name
    dst.mkdir()
    shutil.copy2(src / "presets.toml", dst / "presets.toml")
    example = dst / "example.py"
    example.write_text("# stub\n")
    return example


def test_save_preserves_preset_specific_check_args(tmp_path, monkeypatch):
    example = _copy_example(tmp_path, "03_mesh_sdf_contacts/nut_bolt_sdf")
    monkeypatch.setattr(presets, "_selected", None)
    monkeypatch.setattr(presets, "_overrides", {})
    monkeypatch.setattr(presets, "_file", None)

    tuner = modes.Tuner(example, overrides={"solver.iterations": 8})
    tuner.switch_to = "steel"
    msg = tuner.save("steel", "tuned_steel.toml")

    assert msg.startswith("saved [steel] to tuned_steel.toml")
    saved = tomllib.loads((tmp_path / "nut_bolt_sdf" / "tuned_steel.toml").read_text())
    assert cli.check_args(saved, "steel") == ["--num-frames", "900", "--world-count", "100"]
    assert saved["steel"]["solver"]["iterations"] == 8


def test_save_falls_back_to_file_level_check_args(tmp_path, monkeypatch):
    example = _copy_example(tmp_path, "03_mesh_sdf_contacts/nut_bolt_sdf")
    monkeypatch.setattr(presets, "_selected", None)
    monkeypatch.setattr(presets, "_overrides", {})
    monkeypatch.setattr(presets, "_file", None)

    tuner = modes.Tuner(example, overrides={})
    tuner.switch_to = "xpbd"
    tuner.save("xpbd", "tuned_xpbd.toml")

    saved = tomllib.loads((tmp_path / "nut_bolt_sdf" / "tuned_xpbd.toml").read_text())
    assert cli.check_args(saved, "xpbd") == ["--num-frames", "120", "--world-count", "1"]


def test_save_preserves_explicit_empty_preset_check_args(tmp_path, monkeypatch):
    dst = tmp_path / "demo"
    dst.mkdir()
    (dst / "presets.toml").write_text(
        'example = "demo"\n'
        'default = "steel"\n'
        '[check]\nargs = ["--num-frames", "100"]\n'
        '[steel]\nstatus = "works"\nsim = { fps = 60, substeps = 2 }\ncheck = { args = [] }\n'
    )
    example = dst / "example.py"
    example.write_text("# stub\n")
    monkeypatch.setattr(presets, "_selected", None)
    monkeypatch.setattr(presets, "_overrides", {})
    monkeypatch.setattr(presets, "_file", None)

    tuner = modes.Tuner(example, overrides={})
    tuner.switch_to = "steel"
    tuner.save("steel", "tuned.toml")

    saved = tomllib.loads((dst / "tuned.toml").read_text())
    assert cli.check_args(saved, "steel") == []
