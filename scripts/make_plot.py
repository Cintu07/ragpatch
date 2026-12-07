"""plot wall time per config from the benchmark cell json files.

reads every results/benchmark_*.json that the driver wrote and draws
grouped bars for reference, reference grouped, relp, folded
sequential, and folded grouped when those keys exist in a cell file.
the grouped folded bar is the product. the sequential folded bar is
kept in because its collapse at high row counts is a real finding on
this card and the report covers it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    results_dir = REPO_ROOT / "results"
    cells = sorted(results_dir.glob("benchmark_*.json"))
    if not cells:
        raise SystemExit(f"no benchmark json files under {results_dir}")

    labels = []
    series = {
        "reference": [],
        "reference_grouped": [],
        "relp": [],
        "folded_sequential": [],
        "folded_grouped": [],
    }
    for path in cells:
        payload = json.loads(path.read_text(encoding="utf-8"))
        extra = payload.get("extra", {})
        model = extra.get("model", "?")
        task = extra.get("task", "?")
        n = extra.get("num_examples", "?")
        labels.append(f"{model}\n{task} n={n}")
        configs = extra.get("configs", {})
        for name in series:
            info = configs.get(name, {})
            series[name].append(info.get("wall_s"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.15
    x = range(len(labels))
    offsets = {
        "reference": -2 * width,
        "reference_grouped": -width,
        "relp": 0.0,
        "folded_sequential": width,
        "folded_grouped": 2 * width,
    }
    for name, values in series.items():
        pairs = [(i + offsets[name], v) for i, v in zip(x, values, strict=True) if v is not None]
        if not pairs:
            continue
        xs, ys = zip(*pairs, strict=True)
        ax.bar(xs, ys, width=width, label=name)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("wall time in seconds, lower is better")
    ax.set_title("eap ig attribution time on rtx 5060 laptop 8 gb")
    ax.legend()
    fig.tight_layout()
    out = results_dir / "speedup.png"
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
