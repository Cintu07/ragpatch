"""measure what each part of the deferred engine buys, one step at a time.

every variant adds one change to the one before it and runs in its own
process through bench_folded.py, with a warmup pass and then a timed
pass. rounds go through all variants in order before the next round
starts, so drift in clocks or temperature lands on every variant
alike. the result file keeps every round.

    python scripts/ablate_deferred.py --model gpt2 --task ioi --repeats 3
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from bench_folded import parity_metrics


def deferred(layout: str, per_pass: int, freeze: bool = True, trim: bool = True) -> list[str]:
    args = ["--only", "deferred", "--layout", layout, "--per-pass", str(per_pass)]
    if not freeze:
        args.append("--no-freeze")
    if not trim:
        args.append("--full-logits")
    return args


# name, bench_folded arguments, what the step changes
VARIANTS = [
    ("reference", ["--only", "reference"], "eap ig as published, batch 5"),
    (
        "deferred_scoring",
        deferred("reference", 5, freeze=False, trim=False),
        "gradients summed over ig steps, every edge scored by one matmul per pass",
    ),
    (
        "fused_attention",
        deferred("fused", 5, freeze=False, trim=False),
        "attention output through its fused projection, head outputs rebuilt from hook_z",
    ),
    (
        "lean_qkv",
        deferred("lean", 5, freeze=False, trim=False),
        "no per head residual copies, head input gradients rebuilt through the norm",
    ),
    ("frozen_weights", deferred("lean", 5, trim=False), "no weight gradients"),
    (
        "last_token_logits",
        deferred("lean", 5),
        "unembedding at the one position the metric reads",
    ),
    ("auto_passes", deferred("lean", 0), "passes sized from free memory after a probe pass"),
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="gpt2")
    p.add_argument("--task", default="ioi")
    p.add_argument("--num-examples", type=int, default=100)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "fast"))
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    work = out_dir / "bench_work" / f"ablation_{args.model}_{args.task}"
    work.mkdir(parents=True, exist_ok=True)
    rounds: dict[str, list[dict]] = {name: [] for name, _, _ in VARIANTS}
    for r in range(args.repeats):
        for name, extra_args, _ in VARIANTS:
            config_out = work / f"{name}_r{r}.json"
            cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "bench_folded.py"),
                "--model",
                args.model,
                "--task",
                args.task,
                "--num-examples",
                str(args.num_examples),
                "--config-out",
                str(config_out),
                "--scores-out",
                str(work / f"{name}_r{r}.pt"),
                "--out-dir",
                str(out_dir),
                *extra_args,
            ]
            print(f"round {r} {name}", flush=True)
            subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))
            rounds[name].append(json.loads(config_out.read_text(encoding="utf-8")))

    reference = torch.load(work / "reference_r0.pt", weights_only=True)
    variants = []
    for name, _, change in VARIANTS:
        walls = [rd["results"][0]["wall_s"] for rd in rounds[name]]
        peaks = [rd["results"][0]["peak_vram_bytes"] for rd in rounds[name]]
        entry = {
            "name": name,
            "change": change,
            "wall_s": statistics.median(walls),
            "peak_vram_bytes": int(statistics.median(peaks)),
            "round_walls_s": walls,
            "round_peak_vram_bytes": peaks,
        }
        if name != "reference":
            scores = torch.load(work / f"{name}_r0.pt", weights_only=True)
            entry["parity_vs_reference"] = parity_metrics(reference, scores)
        variants.append(entry)
        print(f"{name}: median {entry['wall_s']:.3f}s rounds {[round(w, 2) for w in walls]}")

    out = {
        "model": args.model,
        "task": args.task,
        "num_examples": args.num_examples,
        "repeats": args.repeats,
        "device": rounds["reference"][0]["results"][0]["device"],
        "variants": variants,
    }
    path = out_dir / f"ablation_{args.model}_{args.task}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
