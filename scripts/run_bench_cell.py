"""drive one benchmark cell with a fresh process per config.

allocator state inside one long process moves the timings around, more
than the batching does. so each config runs in its own subprocess.
bench_folded.py with only mode does the warmup and the timed run for
one config and saves the scores. this driver calls it three times,
loads the saved scores, computes parity against the reference, and
writes the cell json in the same shape bench_folded.py writes in
all in one mode.

circuits land in results/bench_circuits per config label.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from bench_folded import CONFIGS, parity_metrics

from raggedpatch.bench import save_results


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
    p.add_argument("--out-dir", default=str(REPO_ROOT / "results"))
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    work_dir = out_dir / "bench_work" / f"{args.model}_{args.task}"
    work_dir.mkdir(parents=True, exist_ok=True)

    per_config = {}
    for name in CONFIGS:
        config_out = work_dir / f"{name}.json"
        scores_out = work_dir / f"{name}.pt"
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
        print(f"running {name} in a fresh process")
        subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))
        payload = json.loads(config_out.read_text(encoding="utf-8"))
        per_config[name] = payload

    from raggedpatch.bench import BenchResult

    records = []
    for name in CONFIGS:
        rec = per_config[name]["results"][0]
        records.append(
            BenchResult(
                name=name,
                wall_s=rec["wall_s"],
                device=rec["device"],
                peak_vram_bytes=rec["peak_vram_bytes"],
                extra={},
            )
        )

    ref_scores = torch.load(work_dir / "reference.pt", weights_only=True)
    details = dict(per_config["reference"]["extra"])
    details.pop("config", None)
    details.pop("batch_stats", None)
    details["configs"] = {}
    ref_wall = records[0].wall_s
    for name, record in zip(CONFIGS, records, strict=True):
        info = {"wall_s": record.wall_s, "peak_vram_bytes": record.peak_vram_bytes}
        if name != "reference":
            scores = torch.load(work_dir / f"{name}.pt", weights_only=True)
            info["speedup_vs_reference"] = ref_wall / record.wall_s
            info["parity_vs_reference"] = parity_metrics(ref_scores, scores)
            info["batch_stats"] = per_config[name]["extra"].get("batch_stats")
        details["configs"][name] = info
        print(f"{name}: wall={record.wall_s:.3f}s peak_vram={record.peak_vram_bytes}")

    out_path = out_dir / f"benchmark_{args.model}_{args.task}.json"
    save_results(out_path, records, extra=details)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
