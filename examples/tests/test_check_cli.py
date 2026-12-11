# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""`shelf check --solver` never writes results into non-preset tables or empty placeholders."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pytest

from common import cli, presets

SAMPLE_TOML = """\
example = "demo"
default = "steel"

[check]
args = ["--num-frames", "10"]

[gallery]
short = "A demo scene."

[steel]
status = "works"
sim = { fps = 60, substeps = 2 }
solver = { iterations = 4 }

[style3d]
status = "untested"

[kamino]
status = "unsupported"
reason = "not supported"
"""


def _setup_demo(tmp_path: Path, toml_text: str = SAMPLE_TOML) -> Path:
    folder = tmp_path / "demo"
    folder.mkdir()
    (folder / "presets.toml").write_text(toml_text)
    example = folder / "example.py"
    example.write_text("# stub\n")
    return example


def _check_args(solver: str) -> Namespace:
    return Namespace(
        examples=["demo"],
        all=False,
        solver=solver,
        every=False,
        timeout=60,
        dry_run=False,
        presets=None,
        no_matrix=True,
    )


@pytest.mark.parametrize("name", ["gallery", "check", "default", "missing"])
def test_check_solver_rejects_non_preset_keys_without_modifying_toml(tmp_path, monkeypatch, name):
    example = _setup_demo(tmp_path)
    before = (tmp_path / "demo" / "presets.toml").read_text()
    called = []
    monkeypatch.setattr(cli, "find", lambda _: example)
    monkeypatch.setattr(cli, "newton_commit", lambda: "06dd39d0a")
    monkeypatch.setattr(cli, "gpu_name", lambda: "cpu")
    monkeypatch.setattr(cli, "run_check", lambda *a, **k: called.append(a) or (False, "fail", 0.1))

    with pytest.raises(SystemExit) as exc:
        cli.cmd_check(_check_args(name))

    assert exc.value.code == 1
    assert called == []
    assert (tmp_path / "demo" / "presets.toml").read_text() == before
    assert presets.gallery(example)["short"] == "A demo scene."


def test_check_solver_skips_placeholder_without_modifying_toml(tmp_path, monkeypatch, capsys):
    example = _setup_demo(tmp_path)
    before = (tmp_path / "demo" / "presets.toml").read_text()
    called = []
    monkeypatch.setattr(cli, "find", lambda _: example)
    monkeypatch.setattr(cli, "newton_commit", lambda: "06dd39d0a")
    monkeypatch.setattr(cli, "gpu_name", lambda: "cpu")
    monkeypatch.setattr(cli, "run_check", lambda *a, **k: called.append(a) or (False, "fail", 0.1))

    with pytest.raises(SystemExit) as exc:
        cli.cmd_check(_check_args("style3d"))

    assert exc.value.code == 0
    assert called == []
    assert "no preset yet, skipped" in capsys.readouterr().out
    assert (tmp_path / "demo" / "presets.toml").read_text() == before
    assert presets.is_placeholder("style3d", presets.read(example)["style3d"])


def test_check_solver_still_runs_none_preset_without_settings(tmp_path, monkeypatch):
    none_toml = (
        'example = "demo"\n'
        'default = "none"\n'
        '[gallery]\nshort = "Viewer only."\n'
        '[none]\nstatus = "untested"\n'
    )
    example = _setup_demo(tmp_path, none_toml)
    called = []
    monkeypatch.setattr(cli, "find", lambda _: example)
    monkeypatch.setattr(cli, "newton_commit", lambda: "06dd39d0a")
    monkeypatch.setattr(cli, "gpu_name", lambda: "cpu")
    monkeypatch.setattr(cli, "run_check", lambda *a, **k: called.append(a[2]) or (True, "", 0.1))

    with pytest.raises(SystemExit) as exc:
        cli.cmd_check(_check_args("none"))

    assert exc.value.code == 0
    assert called == ["none"]
    assert presets.read(example)["none"]["status"] == "works"
