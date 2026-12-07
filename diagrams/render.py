"""render every chart from the json files in results.

each figure function reads only what it needs, draws it in both themes
through style.py, and writes png plus svg into results/diagrams. a
figure whose input file is missing gets skipped with a printed reason
instead of failing the whole run.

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

REPO_ROOT = HERE.parent
RESULTS = REPO_ROOT / "results"
OUT = RESULTS / "diagrams"
CARD_GB = 8.546484224  # rtx 5060 laptop total memory, bytes over 1e9


def load(name: str) -> dict | None:
    path = RESULTS / name
    if not path.exists():
        print(f"skip: {name} not found")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def gb(n_bytes: float) -> float:
    return n_bytes / 1e9


def ablation(theme: style.Theme) -> None:
    """primary cell. what grouping buys alone and what folding adds."""
    cell = load("benchmark_gpt2_ioi.json")
    if cell is None:
        return
    configs = cell["extra"]["configs"]
    rows = [c for c in ("reference", "reference_grouped", "folded_grouped") if c in configs]
    names = {
        "reference": "reference eap ig",
        "reference_grouped": "+ length grouping",
        "folded_grouped": "+ ig steps folded into the batch",
    }
    style.apply(theme)
    fig, ax = plt.subplots(figsize=(11, 5.4))
    fig.subplots_adjust(left=0.27, right=0.80, top=0.8, bottom=0.17)
    base = configs["reference"]["wall_s"]
    xmax = 34.0
    for i, name in enumerate(rows):
        info = configs[name]
        y = len(rows) - 1 - i
        ax.barh(y, info["wall_s"], height=0.52, color=style.SERIES[name], zorder=2)
        for wall in info.get("round_walls_s") or []:
            if wall <= xmax:
                ax.plot(wall, y, "o", ms=6, mfc=theme.bg, mec=theme.ink, mew=1.1, zorder=3)
            else:
                ax.plot(xmax - 0.4, y, ">", ms=7, color=theme.ink, zorder=3, clip_on=False)
                ax.text(
                    xmax - 1.2,
                    y,
                    f"one run at {wall:.1f} s, off scale",
                    ha="right",
                    va="center",
                    fontsize=9,
                    color=theme.muted,
                )
        ax.text(-0.6, y, names[name], ha="right", va="center", fontsize=11.5, color=theme.ink)
        ax.text(
            info["wall_s"] / 2,
            y,
            f"{info['wall_s']:.1f} s",
            ha="center",
            va="center",
            fontsize=11,
            weight="bold",
            color=theme.bg,
            zorder=4,
        )
        ax.text(
            xmax + 1.2,
            y,
            f"{base / info['wall_s']:.2f}x",
            va="center",
            fontsize=13,
            weight="bold",
            color=style.SERIES[name],
        )
        ax.text(
            xmax + 6.0,
            y,
            f"{gb(info['peak_vram_bytes']):.1f} gb",
            va="center",
            fontsize=11,
            color=theme.muted,
        )
    top = len(rows) - 0.45
    ax.text(xmax + 1.2, top, "speedup", fontsize=9, color=theme.muted)
    ax.text(xmax + 6.0, top, "peak vram", fontsize=9, color=theme.muted)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("wall time in seconds, median of three fresh processes. dots are the single runs")
    style.frame(
        fig,
        "grouping buys 1.11x. folding adds 1.19x on top",
        "edge attribution patching with integrated gradients, "
        "gpt2 small on mib ioi, 100 examples, batch 5",
        "source  results/benchmark_gpt2_ioi.json    rtx 5060 laptop, 8 gb, torch 2.11 cu128",
        theme,
    )
    for path in style.save(fig, OUT, "ablation", theme):
        print(f"wrote {path}")


def cells(theme: style.Theme) -> None:
    """every measured cell. reference against the grouped folded engine."""
    rows = []
    for path in sorted(RESULTS.glob("benchmark_*.json")):
        extra = json.loads(path.read_text(encoding="utf-8"))["extra"]
        configs = extra["configs"]
        if "reference" in configs and "folded_grouped" in configs:
            rows.append((extra, configs["reference"], configs["folded_grouped"]))
    if not rows:
        print("skip: no benchmark cells")
        return
    rows.sort(key=lambda r: r[1]["wall_s"] / r[2]["wall_s"])
    style.apply(theme)
    fig, ax = plt.subplots(figsize=(11, 5.4))
    fig.subplots_adjust(left=0.2, right=0.86, top=0.76, bottom=0.17)
    ref_c, fold_c = style.SERIES["reference"], style.SERIES["folded_grouped"]
    for y, (extra, ref, fold) in enumerate(rows):
        ax.plot(
            [fold["wall_s"], ref["wall_s"]], [y, y], color=theme.muted, lw=2.2, zorder=1, alpha=0.6
        )
        ax.plot(ref["wall_s"], y, "o", ms=11, color=ref_c, zorder=2)
        ax.plot(fold["wall_s"], y, "o", ms=11, color=fold_c, zorder=3)
        tag = f"{extra['model']}  {extra['task']}"
        note = "median of 3" if extra.get("repeats") else "single run"
        ax.text(-1.5, y + 0.1, tag, ha="right", va="center", fontsize=11.5, color=theme.ink)
        ax.text(-1.5, y - 0.22, note, ha="right", va="center", fontsize=8.5, color=theme.muted)
        ax.text(
            ref["wall_s"] + 1.6,
            y,
            f"{ref['wall_s'] / fold['wall_s']:.2f}x",
            va="center",
            fontsize=12.5,
            weight="bold",
            color=fold_c,
        )
    key = {"transform": ax.transAxes, "ha": "right", "fontsize": 10}
    ax.text(1.0, 1.03, "● reference", color=ref_c, **key)
    ax.text(0.86, 1.03, "● folded, grouped", color=fold_c, **key)
    ax.set_xlim(0, max(r[1]["wall_s"] for r in rows) * 1.18)
    ax.set_ylim(-0.6, len(rows) - 0.25)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("wall time in seconds for 100 examples, batch 5, five ig steps")
    style.frame(
        fig,
        "matching scores on every cell, 1.09x to 1.32x faster",
        "folded engine against the reference implementation. parity checked on every row",
        "source  results/benchmark_*.json    "
        "gpt2 cells in fp32 match to 2e-07, qwen cells in bf16 to cosine 0.9999",
        theme,
    )
    for path in style.save(fig, OUT, "cells", theme):
        print(f"wrote {path}")


def memory(theme: style.Theme) -> None:
    """what the speed costs. peak memory against wall time for every run."""
    points = []
    for path in sorted(RESULTS.glob("benchmark_*.json")):
        extra = json.loads(path.read_text(encoding="utf-8"))["extra"]
        for name, info in extra["configs"].items():
            points.append((extra, name, gb(info["peak_vram_bytes"]), info["wall_s"]))
    if not points:
        return
    style.apply(theme)
    fig, ax = plt.subplots(figsize=(11, 5.8))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.16)
    by_cell: dict[str, dict[str, tuple[float, float]]] = {}
    for extra, name, mem, wall in points:
        key = f"{extra['model']} {extra['task']}"
        by_cell.setdefault(key, {})[name] = (mem, wall)
    for key, cfgs in by_cell.items():
        if "reference" in cfgs and "folded_grouped" in cfgs:
            (x0, y0), (x1, y1) = cfgs["reference"], cfgs["folded_grouped"]
            ax.annotate(
                "",
                xy=(x1, y1),
                xytext=(x0, y0),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": theme.muted,
                    "lw": 1.2,
                    "shrinkA": 7,
                    "shrinkB": 7,
                },
            )
            ax.text(x0 - 0.08, y0, key, ha="right", va="center", fontsize=9.5, color=theme.muted)
    seen = set()
    for _, name, mem, wall in points:
        ax.plot(
            mem,
            wall,
            "o",
            ms=10,
            color=style.SERIES[name],
            zorder=3,
            label=style.LABELS[name] if name not in seen else None,
        )
        seen.add(name)
    ax.axvline(CARD_GB, color=style.SERIES["folded_sequential"], lw=1.2, ls=(0, (4, 3)))
    ax.text(
        CARD_GB - 0.06,
        ax.get_ylim()[1] * 0.97,
        "card memory",
        ha="right",
        va="top",
        fontsize=9.5,
        color=style.SERIES["folded_sequential"],
    )
    ax.set_xlim(1.0, CARD_GB + 0.35)
    ax.set_xlabel("peak vram in gb")
    ax.set_ylabel("wall time in seconds")
    leg = ax.legend(frameon=False, loc="upper left", fontsize=10, handletextpad=0.3)
    for text in leg.get_texts():
        text.set_color(theme.ink)
    style.frame(
        fig,
        "speed costs memory. arrows run from reference to folded, grouped",
        "folding keeps activations for every ig step alive in one backward pass. "
        "peak memory rises up to 2.9x",
        "source  results/benchmark_*.json    one point per config per cell",
        theme,
    )
    for path in style.save(fig, OUT, "memory", theme):
        print(f"wrote {path}")


def relp_layers(theme: style.Theme, model: str = "gpt2", task: str = "ioi") -> None:
    """per layer scores against exact noising, each normalised to its largest value."""
    data = load(f"relp_validation_{model}_{task}.json")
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
        ref = load(f"reference_grouped_{model}_ioi_b20.json")
        rel = load(f"relp_{model}_ioi_b20.json")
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
        ablation(theme)
        cells(theme)
        memory(theme)
        relp_layers(theme, "gpt2", "ioi")
        relp_layers(theme, "gpt2", "mcqa")
        relp_layers(theme, "qwen2.5", "ioi")
        relp_speed(theme)


if __name__ == "__main__":
    main()
