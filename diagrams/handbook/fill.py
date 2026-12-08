"""build handbook page 2.2 from the v3 result files.

page-3.0.body.html holds the page with @@NAME@@ tokens where numbers
go. this script reads results/fast, works out every number, puts the
body inside the stylesheet of page 2.1 so both pages share one look,
and writes ragpatch-3.0.html. render.ps1 turns that into a pdf and a
png. a token left unfilled stops the script, so no placeholder can
reach the page.

    python diagrams/handbook/fill.py --tests 35
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parents[1] / "results" / "fast"


def cell(model: str, task: str) -> dict:
    path = V3 / f"benchmark_{model}_{task}.json"
    return json.loads(path.read_text(encoding="utf-8"))["extra"]["configs"]


def sci(x: float) -> str:
    mant, exp = f"{x:.1e}".split("e")
    return f"{mant} x 10<sup>{int(exp)}</sup>"


def axis(top: float, x0: float = 136.0, width: float = 38.0) -> tuple[float, str, str]:
    """axis end in seconds, tick marks and tick labels for detail b."""
    for step in (1, 2, 5, 10, 20, 25, 50, 100):
        if top / step <= 5:
            break
    end = step * -(-top // step)
    n = int(end // step)
    xs = [x0 + width * i / n for i in range(n + 1)]
    ticks = "".join(f'<line x1="{x:.2f}" y1="31" x2="{x:.2f}" y2="32.2"/>' for x in xs)
    labels = "".join(f'<text x="{x:.2f}" y="34.4">{int(step * i)}</text>' for i, x in enumerate(xs))
    return end, ticks, labels


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tests", type=int, required=True, help="pytest pass count for the card")
    args = p.parse_args()

    g = cell("gpt2", "ioi")
    ref, fae, dae = g["reference"], g["folded_grouped"], g["deferred"]
    stats = dae["batch_stats"]
    qwen = [cell("qwen2.5", t) for t in ("ioi", "mcqa")]
    q_x = sorted(c["reference"]["wall_s"] / c["deferred"]["wall_s"] for c in qwen)

    end, ticks, labels = axis(ref["wall_s"])
    scale = 38.0 / end
    values = {
        "G_X": f"{ref['wall_s'] / dae['wall_s']:.1f}",
        "G_ERR": sci(dae["parity_vs_reference"]["max_abs_err"]),
        "G_ERR_HTML": sci(dae["parity_vs_reference"]["max_abs_err"]),
        "G_COS": f"{dae['parity_vs_reference']['cosine_similarity']:.4f}",
        "G_MBT": f"{stats['probe']['bytes_per_token'] / 1e6:.1f}",
        "G_PASSES": str(len(stats["pass_sizes"])),
        "G_REF": f"{ref['wall_s']:.1f}",
        "G_FAE": f"{fae['wall_s']:.1f}",
        "G_DAE": f"{dae['wall_s']:.2f}",
        "G_REF_GB": f"{ref['peak_vram_bytes'] / 1e9:.1f}",
        "G_DAE_GB": f"{dae['peak_vram_bytes'] / 1e9:.1f}",
        "Q_X_RANGE": f"{q_x[0]:.1f} TO {q_x[-1]:.1f}",
        "N_TESTS": str(args.tests),
        "AXIS_TICKS": ticks,
        "AXIS_LABELS": labels,
    }
    for key, info in (("REF", ref), ("FAE", fae), ("DAE", dae)):
        w = info["wall_s"] * scale
        values[f"W_{key}"] = f"{w:.2f}"
        values[f"X_{key}"] = f"{136 + w + 1.2:.2f}"

    body = (HERE / "page-3.0.body.html").read_text(encoding="utf-8")
    body = re.sub(r"@@([A-Z0-9_]+)@@", lambda m: values[m.group(1)], body)
    left = re.findall(r"@@[A-Z0-9_]+@@", body)
    if left:
        raise SystemExit(f"unfilled tokens {left}")

    shell = (HERE / "ragpatch-2.1.html").read_text(encoding="utf-8")
    head, rest = shell.split('<div class="page">', 1)
    script = rest[rest.index("<script>") :]
    head = head.replace(
        "<title>RG2A-03-BLOCK I-(1) Ragpatch Operations Handbook, page 2.1-1</title>",
        "<title>RG2A-03-BLOCK I-(1) Ragpatch Operations Handbook, page 2.2-1</title>",
    )
    page = head + '<div class="page">\n\n' + body + "\n</div>\n\n" + script
    out = HERE / "ragpatch-3.0.html"
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out}")
    for key in ("G_X", "G_REF", "G_DAE", "G_PASSES", "G_MBT", "Q_X_RANGE"):
        print(f"  {key} = {values[key]}")


if __name__ == "__main__":
    main()
