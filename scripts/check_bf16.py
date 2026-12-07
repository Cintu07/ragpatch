"""how far each bf16 run lands from the fp32 scores, on qwen2.5.

qwen2.5 runs in bf16 in the mib setup, so the reference and the
deferred engine both carry bf16 rounding and never match each other
exactly. this runs the deferred engine of this checkout in bf16, then loads
the model in fp32 and runs it again. the engine matches the reference
loop to 1e-9 in float64 tests, so the fp32 run stands in for the exact
scores. the fresh bf16 run and the saved bf16 benchmark runs of every
engine get scored against it.

    python scripts/check_bf16.py --task ioi
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from bench_folded import load_setup, parity_metrics

from ragpatch.deferred import attribute_eap_ig_deferred
from ragpatch.mib_engine import collect_examples


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", default="ioi")
    p.add_argument("--num-examples", type=int, default=100)
    p.add_argument("--work", default=None, help="bench_work folder with the bf16 scores")
    args = p.parse_args()

    setup = argparse.Namespace(
        mib_path=str(REPO_ROOT / "third_party" / "MIB-circuit-track"),
        eap_path=str(REPO_ROOT / "third_party" / "EAP-IG" / "src"),
        model="qwen2.5",
        task=args.task,
        split="train",
        num_examples=args.num_examples,
    )
    model, graph, dataset, metric, _ = load_setup(setup)
    examples = collect_examples(dataset.to_dataloader(batch_size=5))
    # this checkout's deferred engine in bf16, then the same sum in fp32
    assert next(model.parameters()).dtype == torch.bfloat16
    attribute_eap_ig_deferred(model, graph, examples, metric, steps=5, batch_size=5)
    # clone, because the second run writes graph.scores in place
    current = graph.scores.detach().float().cpu().clone()
    model.to(torch.float32)
    model.cfg.dtype = torch.float32
    assert all(p.dtype == torch.float32 for p in model.parameters())
    attribute_eap_ig_deferred(model, graph, examples, metric, steps=5, batch_size=5)
    truth = graph.scores.detach().float().cpu().clone()

    work = Path(args.work or REPO_ROOT / "results" / "v3" / "bench_work" / f"qwen2.5_{args.task}")
    out = {"task": args.task, "truth": "deferred engine, qwen2.5 in fp32", "vs_fp32": {}}
    runs = {"deferred_this_checkout": current}
    for name in ("reference", "folded_grouped", "deferred"):
        path = work / f"{name}_r0.pt"
        if path.exists():
            runs[f"{name}_benchmark_run"] = torch.load(path, weights_only=True).float().cpu()
    for name, scores in runs.items():
        out["vs_fp32"][name] = m = parity_metrics(truth, scores)
        print(
            f"{name:28s} bf16 vs fp32: max err {m['max_abs_err']:.2e} "
            f"rel l2 {m['rel_l2_err']:.2e} cos {m['cosine_similarity']:.6f} "
            f"top1 {m['top1pct_abs_overlap']:.3f}"
        )
    path = REPO_ROOT / "results" / "v3" / f"bf16_check_qwen2.5_{args.task}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
