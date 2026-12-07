"""drive one benchmark cell with a fresh process per config.

allocator state inside one long process moves the timings around, more
than the batching does. so each config runs in its own subprocess.
bench_folded.py with only mode does the warmup and the timed run for
one config and saves the scores. this driver calls it once per repeat
per config, loads the saved scores, computes parity against the
reference, and writes the cell json in the same shape bench_folded.py
writes in all in one mode. wall times in the cell json are medians
across repeats. every round wall time stays in the file as spread.

circuits land in results/bench_circuits per config label.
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
from bench_folded import CONFIGS, parity_metrics

from ragpatch.bench import save_results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="gpt2")
    p.add_argument("--task", default="ioi")
    p.add_argument("--split", default="train")
    p.add_argument("--num-examples", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=5)
    p.add_argument("--ig-steps", type=int, default=5)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument(
        "--configs",
        default=None,
        help="comma list subset of reference,reference_grouped,folded_sequential,folded_grouped",
    )
    p.add_argument("--out-dir", default=str(REPO_ROOT / "results"))
    args = p.parse_args()

    if args.configs:
        configs = [c.strip() for c in args.configs.split(",") if c.strip()]
        bad = [c for c in configs if c not in CONFIGS]
        if bad or not configs:
            raise SystemExit(f"bad config names {bad}. valid configs are {CONFIGS}")
    else:
        configs = list(CONFIGS)
    if args.repeats <= 0:
        raise SystemExit("repeats must be positive")

    out_dir = Path(args.out_dir)
    work_dir = out_dir / "bench_work" / f"{args.model}_{args.task}"
    work_dir.mkdir(parents=True, exist_ok=True)

    per_config: dict[str, list[dict]] = {name: [] for name in configs}
    for repeat_idx in range(args.repeats):
        for name in configs:
            config_out = work_dir / f"{name}_r{repeat_idx}.json"
            scores_out = work_dir / f"{name}_r{repeat_idx}.pt"
            cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "bench_folded.py"),
                "--model",
                args.model,
                "--task",
                args.task,
                "--split",
                args.split,
                "--num-examples",
                str(args.num_examples),
                "--batch-size",
                str(args.batch_size),
                "--ig-steps",
                str(args.ig_steps),
                "--warmup",
                str(args.warmup),
                "--only",
                name,
                "--config-out",
                str(config_out),
                "--scores-out",
                str(scores_out),
                "--out-dir",
                str(out_dir),
            ]
            if args.max_rows is not None:
                cmd += ["--max-rows", str(args.max_rows)]
            print(f"running {name} repeat {repeat_idx} in a fresh process")
            subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))
            payload = json.loads(config_out.read_text(encoding="utf-8"))
            per_config[name].append(payload)

    from ragpatch.bench import BenchResult

    records = []
    medians: dict[str, float] = {}
    for name in configs:
        walls = [round_payload["results"][0]["wall_s"] for round_payload in per_config[name]]
        peaks = [
            round_payload["results"][0]["peak_vram_bytes"] for round_payload in per_config[name]
        ]
        median_wall = statistics.median(walls)
        medians[name] = median_wall
        records.append(
            BenchResult(
                name=name,
                wall_s=median_wall,
                device=per_config[name][0]["results"][0]["device"],
                peak_vram_bytes=int(statistics.median(peaks)),
                extra={},
            )
        )

    first_name = "reference" if "reference" in configs else configs[0]
    details = dict(per_config[first_name][0]["extra"])
    details.pop("config", None)
    details.pop("batch_stats", None)
    details["repeats"] = args.repeats
    details["configs"] = {}
    ref_scores = None
    if "reference" in configs:
        ref_scores = torch.load(work_dir / "reference_r0.pt", weights_only=True)
    ref_wall = medians.get("reference")
    for name, record in zip(configs, records, strict=True):
        walls = [round_payload["results"][0]["wall_s"] for round_payload in per_config[name]]
        peaks = [
            round_payload["results"][0]["peak_vram_bytes"] for round_payload in per_config[name]
        ]
        info = {
            "wall_s": record.wall_s,
            "peak_vram_bytes": record.peak_vram_bytes,
            "round_walls_s": walls,
            "round_peak_vram_bytes": peaks,
            "batch_stats": per_config[name][0]["extra"].get("batch_stats"),
        }
        if ref_scores is not None and name != "reference":
            scores = torch.load(work_dir / f"{name}_r0.pt", weights_only=True)
            info["speedup_vs_reference"] = ref_wall / record.wall_s
            info["parity_vs_reference"] = parity_metrics(ref_scores, scores)
        details["configs"][name] = info
        print(f"{name}: median_wall={record.wall_s:.3f}s rounds={walls}")
        print(f"{name}: peak_vram={record.peak_vram_bytes}")

    out_path = out_dir / f"benchmark_{args.model}_{args.task}.json"
    save_results(out_path, records, extra=details)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
