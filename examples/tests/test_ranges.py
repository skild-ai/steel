# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``common.ranges``: gap-max pattern precedence and Steel Literal enum resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytest

from common import presets, ranges


def _steel_preset() -> presets.Preset:
    return presets._build(
        "demo",
        "steel",
        Path("presets.toml"),
        {"status": "works", "sim": {"fps": 60, "substeps": 2}, "solver": {"solve_mode": "serial"}},
    )


def test_gap_max_settings_use_length_range_instead_of_capacity_range(monkeypatch):
    monkeypatch.setattr(ranges, "_rules", None)
    monkeypatch.setattr(ranges, "_notes", None)
    preset = _steel_preset()

    for key in ("solver.contact_friction_gap_max", "collision.speculative_contact_gap_max"):
        ctrl = ranges.control(key, 0.01, preset)
        assert ctrl.kind == "log" and ctrl.lo == pytest.approx(1e-5) and ctrl.hi == pytest.approx(10.0)

    cap = ranges.control("solver.free_body_constraint_max", 512, preset)
    assert cap.kind == "log" and cap.lo == pytest.approx(16.0) and cap.hi == pytest.approx(1_000_000.0)


def test_steel_solve_mode_comes_from_solver_literal_annotation(monkeypatch):
    monkeypatch.setattr(ranges, "_rules", None)
    monkeypatch.setattr(ranges, "_notes", None)
    preset = _steel_preset()

    class _FakeSteel:
        def __init__(self, model, *, solve_mode: Literal["serial", "colored"] = "serial"):
            pass

    monkeypatch.setattr(presets.Preset, "solver_class", lambda self, solver=None: _FakeSteel)
    ctrl = ranges.control("solver.solve_mode", "serial", preset)
    assert ctrl.kind == "enum" and ctrl.options == ["serial", "colored"]


def test_steel_solve_mode_with_installed_newton(monkeypatch):
    pytest.importorskip("newton")
    monkeypatch.setattr(ranges, "_rules", None)
    monkeypatch.setattr(ranges, "_notes", None)
    preset = _steel_preset()

    ctrl = ranges.control("solver.solve_mode", "serial", preset)
    assert ctrl.kind == "enum" and ctrl.options == ["serial", "colored"]
