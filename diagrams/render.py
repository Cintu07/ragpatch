"""render the project diagrams from the benchmark json files.

outputs land in results/diagrams. two themes ship for the speedup
chart. dark fits social posts. light fits the readme on github.
the pipeline diagram and the correlation chart are dark only.

run it with the repo venv python from the repo root.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"
OUT = RESULTS / "diagrams"

COLORS = {
    "reference": "#8b949e",
    "reference_grouped": "#58a6ff",
    "relp": "#e3b341",
    "folded_sequential": "#f85149",
    "folded_grouped": "#3fb950",
}
CONFIG_ORDER = ["reference", "reference_grouped", "relp", "folded_sequential", "folded_grouped"]


def load_cells():
    cells = []
    for path in sorted(RESULTS.glob("benchmark_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        extra = payload.get("extra", {})
        cells.append(
            {
                "label": f"{extra.get('model', '?')}\n{extra.get('task', '?')}",
                "configs": extra.get("configs", {}),
            }
        )
    return cells


def load_validations():
    rows = []
    for path in sorted(RESULTS.glob("relp_validation_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for class_name, info in payload.get("classes", {}).items():
            rows.append(
                {
                    "cell": f"{payload.get('model', '?')} {payload.get('task', '?')}",
                    "class": class_name,
                    "atp": info["pearson_atp"],
                    "relp": info["pearson_relp"],
                }
            )
    return rows


def style_axes(ax, theme):
    ax.set_facecolor(theme["panel"])
    ax.tick_params(colors=theme["text"], labelsize=11)
    for spine in ax.spines.values():
        spine.set_color(theme["grid"])
    ax.grid(axis="y", color=theme["grid"], linewidth=0.7, alpha=0.55)
    ax.set_axisbelow(True)


def render_speedup(theme, filename):
    cells = load_cells()
    fig, ax = plt.subplots(figsize=(12, 6.75))
    fig.patch.set_facecolor(theme["bg"])
    width = 0.15
    offsets = {name: (i - 2) * width for i, name in enumerate(CONFIG_ORDER)}
    for name in CONFIG_ORDER:
        xs, ys = [], []
        for idx, cell in enumerate(cells):
            info = cell["configs"].get(name)
            if info and info.get("wall_s") is not None:
                xs.append(idx + offsets[name])
                ys.append(info["wall_s"])
        if xs:
            bars = ax.bar(xs, ys, width=width, color=COLORS[name], label=name, edgecolor="none")
            for bar, value in zip(bars, ys, strict=True):
                ax.annotate(
                    f"{value:.1f}s",
                    (bar.get_x() + bar.get_width() / 2, value),
                    textcoords="offset points",
                    xytext=(0, 4),
                    ha="center",
                    fontsize=9,
                    color=theme["text"],
                )
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([c["label"] for c in cells], fontsize=12)
    ax.set_ylabel("wall time in seconds. lower is better", fontsize=12)
    ax.set_title("eap ig attribution time on rtx 5060 laptop 8 gb", fontsize=17, pad=14)
    style_axes(ax, theme)
    for label in ax.get_yticklabels() + ax.get_xticklabels():
        label.set_color(theme["text"])
    ax.title.set_color(theme["text"])
    ax.yaxis.label.set_color(theme["text"])
    legend = ax.legend(frameon=False, fontsize=11, ncol=5, loc="upper left")
    for text in legend.get_texts():
        text.set_color(theme["text"])
    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, ymax * 1.18)
    fig.tight_layout()
    out = OUT / filename
    fig.savefig(out, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {out}")


def render_correlations(theme):
    rows = load_validations()
    if not rows:
        print("no validation rows found. skipping correlation chart")
        return
    fig, ax = plt.subplots(figsize=(12, 6.75))
    fig.patch.set_facecolor(theme["bg"])
    labels = [f"{row['cell']} {row['class']}" for row in rows]
    y = range(len(rows))
    height = 0.34
    ax.barh(
        [i + height / 2 for i in y],
        [r["atp"] for r in rows],
        height=height,
        color="#8b949e",
        label="attribution patching",
    )
    ax.barh(
        [i - height / 2 for i in y],
        [r["relp"] for r in rows],
        height=height,
        color="#e3b341",
        label="relevance patching",
    )
    for idx, row in enumerate(rows):
        for value, offset, color in [
            (row["atp"], height / 2, "#e6edf3"),
            (row["relp"], -height / 2, "#e6edf3"),
        ]:
            xpos = value + (0.03 if value >= 0 else -0.03)
            ha = "left" if value >= 0 else "right"
            ax.annotate(
                f"{value:.2f}", (xpos, idx + offset), ha=ha, va="center", fontsize=11, color=color
            )
    ax.axvline(0, color=theme["text"], linewidth=1.2)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(-1.15, 1.15)
    ax.set_xlabel("pearson correlation with exact patching", fontsize=12)
    ax.set_title("relevance patching against exact activation patching", fontsize=17, pad=14)
    style_axes(ax, theme)
    ax.grid(axis="x", color=theme["grid"], linewidth=0.7, alpha=0.55)
    ax.grid(axis="y", visible=False)
    for label in ax.get_yticklabels() + ax.get_xticklabels():
        label.set_color(theme["text"])
    ax.title.set_color(theme["text"])
    ax.xaxis.label.set_color(theme["text"])
    legend = ax.legend(frameon=False, fontsize=11, loc="upper left")
    for text in legend.get_texts():
        text.set_color(theme["text"])
    fig.tight_layout()
    out = OUT / "relp_correlation_dark.png"
    fig.savefig(out, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {out}")


def box(ax, x, y, w, h, text, face, edge, textcolor="#e6edf3", fontsize=10.5):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.08,rounding_size=0.12",
        facecolor=face,
        edgecolor=edge,
        linewidth=1.4,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=textcolor,
        wrap=True,
    )
    return patch


def arrow(ax, start, end, color):
    patch = FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=22, linewidth=2, color=color
    )
    ax.add_patch(patch)


def render_pipeline(theme):
    fig, ax = plt.subplots(figsize=(12, 6.75))
    fig.patch.set_facecolor(theme["bg"])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.75)
    ax.axis("off")
    ax.text(0.35, 6.25, "ragpatch pipeline", fontsize=22, color=theme["text"], weight="bold")
    ax.text(0.37, 5.82, "same scores. fewer launches.", fontsize=13, color="#8b949e")

    ax.text(0.35, 5.18, "folded eap ig", fontsize=14, color="#3fb950", weight="bold")
    lane1 = [
        "clean and corrupt\npairs",
        "grouped by\ntoken length",
        "capture clean\nand corrupt acts",
        "ig steps folded\ninto batch rows",
        "one backward\nper chunk",
        "edge scores",
    ]
    x = 0.35
    y = 4.15
    w, h, gap = 1.72, 0.78, 0.22
    centers = []
    for text in lane1:
        box(ax, x, y, w, h, text, "#161b22", "#3fb950")
        centers.append((x + w / 2, y + h / 2, x, x + w))
        x += w + gap
    for i in range(len(lane1) - 1):
        arrow(
            ax, (centers[i][3] + 0.02, y + h / 2), (centers[i + 1][2] - 0.02, y + h / 2), "#3fb950"
        )

    ax.text(0.35, 3.15, "relevance patching", fontsize=14, color="#e3b341", weight="bold")
    lane2 = [
        "clean and corrupt\npairs",
        "grouped by\ntoken length",
        "capture clean\nand corrupt acts",
        "one clean backward\nwith detach tricks",
        "edge scores",
    ]
    x = 0.35
    y = 2.15
    w2 = 2.06
    centers2 = []
    for text in lane2:
        box(ax, x, y, w2, h, text, "#161b22", "#e3b341")
        centers2.append((x + w2 / 2, y + h / 2, x, x + w2))
        x += w2 + gap
    for i in range(len(lane2) - 1):
        arrow(
            ax,
            (centers2[i][3] + 0.02, y + h / 2),
            (centers2[i + 1][2] - 0.02, y + h / 2),
            "#e3b341",
        )

    ax.text(
        0.37,
        0.85,
        "row cap from card size plus model shape keeps backward memory inside vram",
        fontsize=12,
        color="#8b949e",
    )
    ax.text(
        0.37,
        0.45,
        "validated against exact patching and the reference implementation",
        fontsize=12,
        color="#8b949e",
    )
    out = OUT / "pipeline_dark.png"
    fig.savefig(out, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dark = {"bg": "#0d1117", "panel": "#0d1117", "grid": "#30363d", "text": "#e6edf3"}
    light = {"bg": "#ffffff", "panel": "#ffffff", "grid": "#d0d7de", "text": "#1f2328"}
    render_speedup(dark, "speedup_dark.png")
    render_speedup(light, "speedup_light.png")
    render_correlations(dark)
    render_pipeline(dark)


if __name__ == "__main__":
    main()
