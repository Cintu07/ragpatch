"""shared look for every chart in this repo.

one palette, one type scale, one layout rule. a chart gets a title and
a subtitle set flush left above the plot, labels sit on the data
instead of in a legend box, and a source line names the json file the
numbers came from. colours keep one meaning across every figure, so
purple always means the deferred engine, green the folded engine and
amber relevance patching.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# config name to colour. picked to stay apart under the common forms of
# colour blindness and to hold contrast on both themes.
SERIES = {
    "reference": "#8b949e",
    "reference_grouped": "#4c9be8",
    "folded_sequential": "#e5534b",
    "folded_grouped": "#3fb950",
    "relp": "#e3b341",
    "deferred": "#a371f7",
}

LABELS = {
    "reference": "reference",
    "reference_grouped": "reference, grouped",
    "folded_sequential": "folded, sequential",
    "folded_grouped": "folded, grouped",
    "relp": "relevance patching",
    "deferred": "deferred engine",
}


@dataclass(frozen=True)
class Theme:
    name: str
    bg: str
    ink: str
    muted: str
    grid: str
    exact: str


DARK = Theme("dark", bg="#0d1117", ink="#e6edf3", muted="#8b949e", grid="#21262d", exact="#f0f6fc")
LIGHT = Theme(
    "light", bg="#ffffff", ink="#1f2328", muted="#656d76", grid="#eaeef2", exact="#1f2328"
)
THEMES = (DARK, LIGHT)


def _font_family() -> list[str]:
    available = {f.name for f in font_manager.fontManager.ttflist}
    preferred = ["Inter", "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]
    return [name for name in preferred if name in available] or ["DejaVu Sans"]


def apply(theme: Theme) -> None:
    plt.rcParams.update(
        {
            "font.family": _font_family(),
            "font.size": 11,
            "axes.facecolor": theme.bg,
            "figure.facecolor": theme.bg,
            "savefig.facecolor": theme.bg,
            "axes.edgecolor": theme.grid,
            "axes.labelcolor": theme.muted,
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": theme.grid,
            "grid.linewidth": 0.8,
            "xtick.color": theme.muted,
            "ytick.color": theme.muted,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "text.color": theme.ink,
            "svg.fonttype": "none",
        }
    )


def frame(fig, title: str, subtitle: str, source: str, theme: Theme) -> None:
    """title and subtitle flush left at the top, source line at the bottom."""
    fig.text(0.035, 0.955, title, fontsize=17, weight="bold", color=theme.ink, va="top")
    fig.text(0.035, 0.895, subtitle, fontsize=11, color=theme.muted, va="top")
    fig.text(0.035, 0.03, source, fontsize=8.5, color=theme.muted, va="bottom")


def save(fig, out_dir: Path, name: str, theme: Theme) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "svg"):
        path = out_dir / f"{name}_{theme.name}.{ext}"
        fig.savefig(path, dpi=220)
        paths.append(path)
    plt.close(fig)
    return paths
