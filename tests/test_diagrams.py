"""the chart kit renders every figure from the committed result files.

runs on cpu in a few seconds. the output goes to a temp folder so the
committed charts stay untouched.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "diagrams"))

import render  # noqa: E402
import style  # noqa: E402


def test_every_config_has_one_colour_and_label():
    configs = {
        "reference",
        "reference_grouped",
        "relp",
        "folded_sequential",
        "folded_grouped",
        "deferred",
    }
    assert set(style.SERIES) == configs
    assert set(style.LABELS) == configs
    assert len(set(style.SERIES.values())) == len(configs)


def test_render_writes_both_themes_and_formats(tmp_path, monkeypatch):
    monkeypatch.setattr(render, "OUT", tmp_path)
    render.main()
    names = {p.name for p in tmp_path.iterdir()}
    stems = ("speedup", "steps", "cells", "memory", "relp_layers_gpt2_ioi", "relp_speed")
    for stem in stems:
        for theme in ("dark", "light"):
            for ext in ("png", "svg"):
                assert f"{stem}_{theme}.{ext}" in names
