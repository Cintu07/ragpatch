"""render every chart from the json files in results.

each figure function reads only what it needs, draws it in both themes
through style.py, and writes png plus svg into results/diagrams. a
figure whose input file is missing gets skipped with a printed reason
instead of failing the whole run. titles take their numbers from the
data, so a new benchmark run cannot leave an old claim on a chart.

run from the repo root with the venv python.

    python diagrams/render.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib.pyplot as plt
import style
from matplotlib import ticker

REPO_ROOT = HERE.parent
RESULTS = REPO_ROOT / "results"
V3 = RESULTS / "v3"
OUT = RESULTS / "diagrams"
CARD_GB = 8.546484224  # rtx 5060 laptop total memory, bytes over 1e9
HARDWARE = "rtx 5060 laptop, 8 gb, torch 2.11 cu128"
ENGINES = ("reference", "folded_grouped", "deferred")


def load(path: Path) -> dict | None:
    if not path.exists():
        print(f"skip: {path.relative_to(REPO_ROOT)} not found")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def gb(n_bytes: float) -> float:
    return n_bytes / 1e9


def v3_cells() -> list[dict]:
    cells = []
    for path in sorted(V3.glob("benchmark_*.json")):
        extra = json.loads(path.read_text(encoding="utf-8"))["extra"]
        if all(name in extra["configs"] for name in ENGINES):
            extra["source"] = path.name
            cells.append(extra)
    return cells


def plain_log_ticks(axis, lo: float, hi: float) -> None:
    """seconds as plain numbers on a log axis, 1 2 5 10 20 50 and so on."""
    marks = [m * 10**e for e in range(-1, 4) for m in (1, 2, 5)]
    axis.set_major_locator(ticker.FixedLocator([m for m in marks if lo <= m <= hi]))
    axis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(ticker.NullLocator())


def gain(cell: dict) -> float:
    """reference wall time over deferred wall time."""
    return cell["configs"]["reference"]["wall_s"] / cell["configs"]["deferred"]["wall_s"]


def speedup(theme: style.Theme) -> None:
    """primary cell. every engine on gpt2 ioi, with every repeat as a dot."""
    cell = load(V3 / "benchmark_gpt2_ioi.json")
    if cell is None:
        return
    configs = cell["extra"]["configs"]
    order = ("reference", "reference_grouped", "folded_grouped", "deferred")
    rows = [c for c in order if c in configs]
    names = {
        "reference": "reference eap ig",
        "reference_grouped": "reference, length grouped",
        "folded_grouped": "folded engine",
        "deferred": "deferred engine",
    }
    base = configs["reference"]["wall_s"]
    best = configs["deferred"]["wall_s"]
    style.apply(theme)
    fig, ax = plt.subplots(figsize=(11, 5.6))
    fig.subplots_adjust(left=0.24, right=0.80, top=0.79, bottom=0.17)
    xmax = base * 1.2
    for i, name in enumerate(rows):
        info = configs[name]
        y = len(rows) - 1 - i
        ax.barh(y, info["wall_s"], height=0.56, color=style.SERIES[name], zorder=2)
        in_scale = [w for w in info.get("round_walls_s") or [] if w <= xmax]
        for wall in info.get("round_walls_s") or []:
            if wall <= xmax:
                ax.plot(wall, y, "o", ms=6, mfc=theme.bg, mec=theme.ink, mew=1.1, zorder=3)
            else:
                ax.plot(xmax * 0.99, y, ">", ms=7, color=theme.ink, zorder=3, clip_on=False)
                ax.text(
                    xmax * 0.97,
                    y + 0.36,
                    f"one run at {wall:.1f} s",
                    ha="right",
                    fontsize=8.5,
                    color=theme.muted,
                )
        ax.text(-xmax * 0.015, y, names[name], ha="right", va="center", fontsize=11.5)
        # the value label starts after the last dot so the two never touch
        label_x = max([info["wall_s"], *in_scale]) + xmax * 0.02
        ax.text(label_x, y, f"{info['wall_s']:.2f} s", va="center", fontsize=10.5, zorder=4)
        ax.text(
            xmax * 1.03,
            y,
            f"{base / info['wall_s']:.1f}x",
            va="center",
            fontsize=13,
            weight="bold",
            color=style.SERIES[name] if name != "reference" else theme.muted,
        )
        ax.text(
            xmax * 1.17,
            y,
            f"{gb(info['peak_vram_bytes']):.1f} gb",
            va="center",
            fontsize=11,
            color=theme.muted,
        )
    top = len(rows) - 0.42
    ax.text(xmax * 1.03, top, "speedup", fontsize=9, color=theme.muted)
    ax.text(xmax * 1.17, top, "peak vram", fontsize=9, color=theme.muted)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("wall time in seconds, median of three fresh processes. dots are single runs")
    parity = configs["deferred"]["parity_vs_reference"]
    style.frame(
        fig,
        f"the same edge scores, {base / best:.1f}x faster",
        "eap ig on mib ioi, gpt2 small, 100 examples, five ig steps. "
        f"largest score difference {parity['max_abs_err']:.1e}",
        f"source  results/v3/benchmark_gpt2_ioi.json    {HARDWARE}",
        theme,
    )
    for path in style.save(fig, OUT, "speedup", theme):
        print(f"wrote {path}")


def cells(theme: style.Theme) -> None:
    """every cell. reference, folded engine and deferred engine on a log axis."""
    rows = v3_cells()
    if not rows:
        print("skip: no v3 benchmark cells")
        return
    rows.sort(
        key=lambda c: c["configs"]["reference"]["wall_s"] / c["configs"]["deferred"]["wall_s"]
    )
    style.apply(theme)
    fig, ax = plt.subplots(figsize=(11, 5.6))
    fig.subplots_adjust(left=0.19, right=0.88, top=0.76, bottom=0.17)
    lo = min(c["configs"]["deferred"]["wall_s"] for c in rows) * 0.6
    hi = max(c["configs"]["reference"]["wall_s"] for c in rows) * 1.6
    for y, cell in enumerate(rows):
        cfg = cell["configs"]
        ref, fold, dfr = (cfg[n]["wall_s"] for n in ENGINES)
        ax.plot([dfr, ref], [y, y], color=theme.muted, lw=2, alpha=0.5, zorder=1)
        for name, wall, size in (("reference", ref, 11), ("folded_grouped", fold, 9)):
            ax.plot(wall, y, "o", ms=size, color=style.SERIES[name], zorder=2)
        ax.plot(dfr, y, "o", ms=12, color=style.SERIES["deferred"], zorder=3)
        ax.text(lo * 0.93, y + 0.1, f"{cell['model']}  {cell['task']}", ha="right", fontsize=11.5)
        cos = cfg["deferred"]["parity_vs_reference"]["cosine_similarity"]
        ax.text(
            lo * 0.93, y - 0.25, f"cosine {cos:.5f}", ha="right", fontsize=8.5, color=theme.muted
        )
        ax.text(
            ref * 1.12,
            y,
            f"{ref / dfr:.1f}x",
            va="center",
            fontsize=13,
            weight="bold",
            color=style.SERIES["deferred"],
        )
    key = {"transform": ax.transAxes, "ha": "right", "fontsize": 10}
    ax.text(1.0, 1.03, "● reference", color=style.SERIES["reference"], **key)
    ax.text(0.84, 1.03, "● folded engine", color=style.SERIES["folded_grouped"], **key)
    ax.text(0.65, 1.03, "● deferred engine", color=style.SERIES["deferred"], **key)
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    plain_log_ticks(ax.xaxis, lo, hi)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("wall time in seconds, log scale. median of three fresh processes per engine")
    speedups = [
        c["configs"]["reference"]["wall_s"] / c["configs"]["deferred"]["wall_s"] for c in rows
    ]
    style.frame(
        fig,
        f"{min(speedups):.1f}x to {max(speedups):.1f}x faster on every model and task",
        "100 examples, five ig steps. gpt2 in fp32, qwen2.5 0.5b in bf16. "
        "parity against the reference on every row",
        f"source  results/v3/benchmark_*.json    {HARDWARE}",
        theme,
    )
    for path in style.save(fig, OUT, "cells", theme):
        print(f"wrote {path}")


STEP_NAMES = {
    "reference": "reference eap ig",
    "deferred_scoring": "+ deferred scoring",
    "fused_attention": "+ fused attention output",
    "lean_qkv": "+ lean qkv inputs",
    "frozen_weights": "+ frozen weights",
    "last_token_logits": "+ last token logits",
    "auto_passes": "+ passes sized from memory",
}


def steps(theme: style.Theme) -> None:
    """the deferred engine built up one change at a time."""
    data = load(V3 / "ablation_gpt2_ioi.json")
    if data is None:
        return
    variants = data["variants"]
    base = variants[0]["wall_s"]
    style.apply(theme)
    fig, ax = plt.subplots(figsize=(11, 6.4))
    fig.subplots_adjust(left=0.27, right=0.80, top=0.81, bottom=0.14)
    xmax = max(max(v["round_walls_s"]) for v in variants) * 1.18
    for i, v in enumerate(variants):
        y = len(variants) - 1 - i
        colour = style.SERIES["reference"] if i == 0 else style.SERIES["deferred"]
        ax.barh(y, v["wall_s"], height=0.58, color=colour, alpha=1.0 if i else 0.9, zorder=2)
        for wall in v["round_walls_s"]:
            ax.plot(wall, y, "o", ms=5, mfc=theme.bg, mec=theme.ink, mew=1, zorder=3)
        ax.text(-xmax * 0.015, y, STEP_NAMES.get(v["name"], v["name"]), ha="right", va="center")
        label_x = max([v["wall_s"], *v["round_walls_s"]]) + xmax * 0.018
        ax.text(label_x, y, f"{v['wall_s']:.2f} s", va="center", fontsize=10)
        ax.text(
            xmax * 1.03,
            y,
            f"{base / v['wall_s']:.1f}x",
            va="center",
            fontsize=12.5,
            weight="bold",
            color=colour if i else theme.muted,
        )
        ax.text(
            xmax * 1.16,
            y,
            f"{gb(v['peak_vram_bytes']):.1f} gb",
            va="center",
            fontsize=10.5,
            color=theme.muted,
        )
    top = len(variants) - 0.4
    ax.text(xmax * 1.03, top, "vs reference", fontsize=9, color=theme.muted)
    ax.text(xmax * 1.16, top, "peak vram", fontsize=9, color=theme.muted)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, len(variants) - 0.25)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("wall time in seconds, median of three fresh processes. dots are single runs")
    worst = max(v["parity_vs_reference"]["max_abs_err"] for v in variants[1:])
    style.frame(
        fig,
        "where the speed comes from",
        f"{data['model']} {data['task']}, {data['num_examples']} examples. each row adds one "
        f"change to the row above. largest score difference on any row {worst:.1e}",
        f"source  results/v3/ablation_{data['model']}_{data['task']}.json    {HARDWARE}",
        theme,
    )
    for path in style.save(fig, OUT, "steps", theme):
        print(f"wrote {path}")


def memory(theme: style.Theme) -> None:
    """peak memory of each engine on each cell, as grouped bars."""
    rows = v3_cells()
    if not rows:
        return
    style.apply(theme)
    fig, ax = plt.subplots(figsize=(11, 5.8))
    fig.subplots_adjust(left=0.17, right=0.95, top=0.76, bottom=0.15)
    height = 0.24
    for y0, cell in enumerate(reversed(rows)):
        for k, name in enumerate(ENGINES):
            y = y0 + (1 - k) * height
            peak = gb(cell["configs"][name]["peak_vram_bytes"])
            ax.barh(y, peak, height=height * 0.9, color=style.SERIES[name], zorder=2)
            ax.text(peak + 0.06, y, f"{peak:.1f}", va="center", fontsize=9.5, color=theme.muted)
        ax.text(
            -0.15, y0, f"{cell['model']}  {cell['task']}", ha="right", va="center", fontsize=11.5
        )
    ax.axvline(CARD_GB, color=style.SERIES["folded_sequential"], lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(
        CARD_GB - 0.06,
        len(rows) - 0.45,
        "card memory",
        ha="right",
        fontsize=9.5,
        color=style.SERIES["folded_sequential"],
    )
    key = {"transform": ax.transAxes, "ha": "right", "fontsize": 10}
    ax.text(1.0, 1.03, "● reference", color=style.SERIES["reference"], **key)
    ax.text(0.84, 1.03, "● folded engine", color=style.SERIES["folded_grouped"], **key)
    ax.text(0.65, 1.03, "● deferred engine", color=style.SERIES["deferred"], **key)
    ax.set_xlim(0, CARD_GB + 0.3)
    ax.set_ylim(-0.55, len(rows) - 0.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("peak vram in gb, median of three runs")
    ratios = [
        c["configs"]["deferred"]["peak_vram_bytes"] / c["configs"]["reference"]["peak_vram_bytes"]
        for c in rows
    ]
    below = all(
        c["configs"]["deferred"]["peak_vram_bytes"]
        < c["configs"]["folded_grouped"]["peak_vram_bytes"]
        for c in rows
    )
    style.frame(
        fig,
        "what the speed costs in memory",
        f"the deferred engine fills free memory on purpose. its peak is {min(ratios):.1f}x to "
        f"{max(ratios):.1f}x the reference"
        + (", under the folded engine on every cell" if below else ""),
        f"source  results/v3/benchmark_*.json    {HARDWARE}",
        theme,
    )
    for path in style.save(fig, OUT, "memory", theme):
        print(f"wrote {path}")


def relp_layers(theme: style.Theme, model: str = "gpt2", task: str = "ioi") -> None:
    """per layer scores against exact noising, each normalised to its largest value."""
    data = load(RESULTS / f"relp_validation_{model}_{task}.json")
    if data is None:
        return
    classes = data["classes"]
    if "exact_noising_scores" not in classes["mlp_out"]:
        print(f"skip: {model} {task} validation has no noising scores yet")
        return
    style.apply(theme)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.74, bottom=0.17, wspace=0.08)

    def norm(vec):
        peak = max(abs(v) for v in vec) or 1.0
        return [v / peak for v in vec]

    for ax, class_name, title in zip(
        axes, ("mlp_out", "attn_out"), ("mlp outputs", "attention outputs"), strict=True
    ):
        info = classes[class_name]
        layers = list(range(len(info["atp_scores"])))
        ax.axhline(0, color=theme.grid, lw=1.2)
        ax.plot(
            layers,
            norm(info["exact_noising_scores"]),
            color=theme.exact,
            lw=3.2,
            zorder=2,
            label="exact patching",
        )
        ax.plot(
            layers,
            norm(info["atp_scores"]),
            color=style.SERIES["reference"],
            lw=2,
            marker="o",
            ms=5,
            zorder=3,
            label="attribution patching",
        )
        ax.plot(
            layers,
            norm(info["relp_scores"]),
            color=style.SERIES["relp"],
            lw=2,
            marker="o",
            ms=5,
            zorder=4,
            label="relevance patching",
        )
        robust = info["robust"]
        ax.set_title(
            f"{title}    pearson  attribution {robust['atp']['pearson_noising']:.3f}   "
            f"relevance {robust['relp']['pearson_noising']:.3f}",
            loc="left",
            fontsize=11,
            color=theme.ink,
            pad=10,
        )
        ax.set_xticks(layers)
        ax.set_xlabel("layer")
    axes[0].set_ylabel("score over its largest value")
    mlp = classes["mlp_out"]
    r = mlp["robust"]
    # the headline follows the numbers. relevance patching wins this cell
    # only when its mlp pearson clears plain gradients by a wide margin,
    # and loses it when it trails on every metric of both classes.
    relp_wins = r["relp"]["pearson_noising"] - r["atp"]["pearson_noising"] > 0.3
    relp_loses = all(
        classes[c]["robust"]["relp"][m] < classes[c]["robust"]["atp"][m]
        for c in ("mlp_out", "attn_out")
        for m in classes[c]["robust"]["atp"]
    )
    if relp_wins:
        title = "relevance patching fixes the node attribution patching gets wrong"
        top = int(mlp["top_node"].split(".")[1])
        axes[0].annotate(
            f"mlp{top}. plain gradients miss the\nlargest effect in the model",
            xy=(top, norm(mlp["atp_scores"])[top]),
            xytext=(top + 2.2, -0.62),
            fontsize=9.5,
            color=theme.ink,
            arrowprops={"arrowstyle": "-|>", "color": theme.muted, "lw": 1},
        )
    elif relp_loses:
        title = "relevance patching trails plain gradients on this task"
    else:
        title = "relevance patching against plain gradients, layer by layer"
    leg = axes[1].legend(frameon=False, loc="lower left", fontsize=10)
    for text in leg.get_texts():
        text.set_color(theme.ink)
    style.frame(
        fig,
        title,
        f"{model} {task}, 100 examples. mlp pearson with the largest node removed: "
        f"attribution {r['atp']['pearson_noising_without_top']:.2f}, "
        f"relevance {r['relp']['pearson_noising_without_top']:.2f}",
        f"source  results/relp_validation_{model}_{task}.json    "
        "exact target patches corrupt activations "
        "into the clean run, matching where both estimators take their gradient",
        theme,
    )
    for path in style.save(fig, OUT, f"relp_layers_{model}_{task}", theme):
        print(f"wrote {path}")


def relp_speed(theme: style.Theme) -> None:
    """batch 20 timing for the single backward pass against the grouped reference."""
    pairs = []
    for model in ("gpt2", "qwen2.5"):
        ref = load(RESULTS / f"reference_grouped_{model}_ioi_b20.json")
        rel = load(RESULTS / f"relp_{model}_ioi_b20.json")
        if ref and rel:
            pairs.append((model, ref["results"][0], rel["results"][0]))
    if not pairs:
        return
    style.apply(theme)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    fig.subplots_adjust(left=0.2, right=0.9, top=0.76, bottom=0.17)
    y = 0
    ticks = []
    for model, ref, rel in pairs:
        for name, rec, off in (("reference_grouped", ref, 0.21), ("relp", rel, -0.21)):
            ax.barh(y + off, rec["wall_s"], height=0.36, color=style.SERIES[name], zorder=2)
            ax.text(
                rec["wall_s"] * 1.12,
                y + off,
                f"{rec['wall_s']:.1f} s   {gb(rec['peak_vram_bytes']):.1f} gb",
                va="center",
                fontsize=10,
                color=theme.ink,
            )
        ticks.append((y, f"{model}  ioi"))
        y -= 1.25
    ax.set_xscale("log")
    ax.set_xlim(1, 3000)
    ax.set_yticks([t for t, _ in ticks])
    ax.set_yticklabels([lbl for _, lbl in ticks], fontsize=11.5, color=theme.ink)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.text(
        2400,
        ticks[0][0] + 0.21,
        style.LABELS["reference_grouped"],
        ha="right",
        va="center",
        fontsize=9.5,
        color=style.SERIES["reference_grouped"],
    )
    ax.text(
        2400,
        ticks[0][0] - 0.21,
        style.LABELS["relp"],
        ha="right",
        va="center",
        fontsize=9.5,
        color=style.SERIES["relp"],
    )
    if len(ticks) > 1:
        ax.text(
            2400,
            ticks[1][0] + 0.55,
            "reference ran at the card limit and slowed\n"
            "to minutes per batch. not an algorithm ratio",
            ha="right",
            va="center",
            fontsize=9,
            color=theme.muted,
        )
    ax.set_xlabel("wall time in seconds, log scale, 100 examples at batch 20. single runs")
    style.frame(
        fig,
        "one backward pass instead of five",
        "relevance patching is a different estimator from eap ig, "
        "so this compares methods, not one method sped up",
        "source  results/relp_*_ioi_b20.json and results/reference_grouped_*_ioi_b20.json",
        theme,
    )
    for path in style.save(fig, OUT, "relp_speed", theme):
        print(f"wrote {path}")


def main() -> None:
    for theme in style.THEMES:
        speedup(theme)
        steps(theme)
        cells(theme)
        memory(theme)
        relp_layers(theme, "gpt2", "ioi")
        relp_layers(theme, "gpt2", "mcqa")
        relp_layers(theme, "qwen2.5", "ioi")
        relp_speed(theme)


if __name__ == "__main__":
    main()
