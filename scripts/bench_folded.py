"""benchmark reference eap ig against the folded engine. same examples.

five configs per cell. reference uses the mib codes own attribute
function. reference_grouped runs that same function over batches
grouped by token length with no folding, which isolates the grouping
effect. relp runs the relevance patching variant with grouped
batches and one backward pass. folded_sequential uses the folded
engine with plain batches. folded_grouped adds grouping by token
length on top of folding.

run with no only flag to do every config in one process. that mode is
handy for a quick parity check. allocator state carries between
configs in that mode, so treat its timings as indicative only. for
numbers worth publishing use only mode once per config and let
run_bench_cell.py drive fresh processes and aggregate. each process
warms up on its own config and then times itself.
"""

from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch

from ragpatch.batching import batch_stats, length_grouped_batches, sequential_batches
from ragpatch.bench import BenchResult, measure, save_results
from ragpatch.deferred import LAYOUTS, attribute_eap_ig_deferred
from ragpatch.mib_engine import (
    attribute_eap_ig_folded,
    attribute_relp,
    collect_examples,
    pair_token_lengths,
)

CONFIGS = (
    "reference",
    "reference_grouped",
    "relp",
    "folded_sequential",
    "folded_grouped",
    "deferred",
)


def parity_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    ref = reference.detach().float().flatten()
    cand = candidate.detach().float().flatten()
    diff = cand - ref
    denom = ref.norm().item() or 1.0
    cos = torch.nn.functional.cosine_similarity(ref, cand, dim=0).item()
    k = max(1, int(0.01 * ref.numel()))
    ref_top = set(torch.topk(ref.abs(), k).indices.tolist())
    cand_top = set(torch.topk(cand.abs(), k).indices.tolist())
    overlap = len(ref_top & cand_top) / k
    return {
        "max_abs_err": diff.abs().max().item(),
        "mean_abs_err": diff.abs().mean().item(),
        "rel_l2_err": (diff.norm().item() / denom),
        "cosine_similarity": cos,
        "top1pct_abs_overlap": overlap,
        "n_edges_scored": int(ref.numel()),
    }


def load_setup(args):
    mib_path = Path(args.mib_path)
    eap_src = Path(args.eap_path)
    sys.path.insert(0, str(mib_path))
    sys.path.insert(0, str(eap_src))

    from eap.graph import Graph
    from MIB_circuit_track.dataset import HFEAPDataset
    from MIB_circuit_track.metrics import get_metric
    from MIB_circuit_track.utils import MODEL_NAME_TO_FULLNAME, TASKS_TO_HF_NAMES
    from transformer_lens import HookedTransformer

    full_name = MODEL_NAME_TO_FULLNAME[args.model]
    kwargs = {"attn_implementation": "eager"}
    if args.model in ("qwen2.5", "gemma2", "llama3"):
        kwargs["torch_dtype"] = torch.bfloat16
    model = HookedTransformer.from_pretrained(full_name, **kwargs)
    model.cfg.use_split_qkv_input = True
    model.cfg.use_attn_result = True
    model.cfg.use_hook_mlp_in = True
    model.cfg.ungroup_grouped_query_attention = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    graph = Graph.from_model(model)
    hf_task_name = f"mib-bench/{TASKS_TO_HF_NAMES[args.task]}"
    dataset = HFEAPDataset(
        hf_task_name,
        model.tokenizer,
        split=args.split,
        task=args.task,
        model_name=args.model,
        num_examples=args.num_examples,
    )
    metric = get_metric("logit_diff", args.task, model.tokenizer, model)
    attribution_metric = partial(metric, mean=True, loss=True)
    return model, graph, dataset, attribution_metric, device


def save_circuit(graph, out_dir: Path, label: str, args) -> Path:
    path = out_dir / label / f"{args.task}_{args.model}" / "importances.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    graph.to_json(str(path))
    return path


def make_runner(name, model, graph, dataset, metric, examples, args):
    from eap.attribute import attribute

    if name in ("reference", "reference_grouped"):
        grouped_ref = name == "reference_grouped"
        lengths = pair_token_lengths(model, examples)
        if grouped_ref:
            batches_idx = length_grouped_batches(lengths, args.batch_size)
        else:
            batches_idx = sequential_batches(len(lengths), args.batch_size)
        stats = batch_stats(lengths, batches_idx)
        stats_dict = {
            "n_examples": stats.n_examples,
            "n_batches": stats.n_batches,
            "ragged_tokens": stats.ragged_tokens,
            "padded_tokens": stats.padded_tokens,
            "padding_waste_fraction": stats.padding_waste_fraction,
            "grouped": grouped_ref,
            "steps": args.ig_steps,
            "batch_size": args.batch_size,
            "max_rows": args.max_rows,
        }
        grouped_batches = [
            (
                [examples[i][0] for i in idx],
                [examples[i][1] for i in idx],
                tuple(examples[i][2] for i in idx),
            )
            for idx in batches_idx
        ]

        def run_reference():
            loader = (
                grouped_batches
                if grouped_ref
                else dataset.to_dataloader(batch_size=args.batch_size)
            )
            attribute(
                model,
                graph,
                loader,
                metric,
                "EAP-IG-inputs",
                "patching",
                ig_steps=args.ig_steps,
                intervention_dataloader=loader,
            )
            return graph.scores.clone(), stats_dict

        return run_reference

    if name == "relp":

        def run_relp():
            stats = attribute_relp(
                model,
                graph,
                examples,
                metric,
                batch_size=args.batch_size,
                grouped=True,
            )
            return graph.scores.clone(), stats

        return run_relp

    if name == "deferred":

        def run_deferred():
            stats = attribute_eap_ig_deferred(
                model,
                graph,
                examples,
                metric,
                steps=args.ig_steps,
                batch_size=args.batch_size,
                examples_per_pass=args.per_pass or None,
                # --max-rows is the folded engine's cap. the deferred
                # engine sizes its passes from free memory instead.
                max_rows=None,
                layout=args.layout,
                freeze_weights=not args.no_freeze,
                trim_logits=not args.full_logits,
            )
            return graph.scores.clone(), stats

        return run_deferred

    grouped = name == "folded_grouped"

    def run_folded():
        stats = attribute_eap_ig_folded(
            model,
            graph,
            examples,
            metric,
            steps=args.ig_steps,
            batch_size=args.batch_size,
            grouped=grouped,
            max_rows=args.max_rows,
        )
        return graph.scores.clone(), stats

    return run_folded


def cell_details(args, n_examples):
    return {
        "model": args.model,
        "task": args.task,
        "split": args.split,
        "num_examples": n_examples,
        "batch_size": args.batch_size,
        "ig_steps": args.ig_steps,
        "max_rows": args.max_rows,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mib-path", default=str(REPO_ROOT / "third_party" / "MIB-circuit-track"))
    p.add_argument("--eap-path", default=str(REPO_ROOT / "third_party" / "EAP-IG" / "src"))
    p.add_argument("--model", default="gpt2")
    p.add_argument("--task", default="ioi")
    p.add_argument("--split", default="train")
    p.add_argument("--num-examples", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=5)
    p.add_argument("--ig-steps", type=int, default=5)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument(
        "--per-pass",
        type=int,
        default=0,
        help="examples per pass for deferred. 0 sizes passes from free memory",
    )
    p.add_argument("--layout", choices=LAYOUTS, default="lean", help="deferred only")
    p.add_argument("--no-freeze", action="store_true", help="deferred only, keep weight grads")
    p.add_argument("--full-logits", action="store_true", help="deferred only, logits everywhere")
    p.add_argument("--only", choices=CONFIGS, default=None)
    p.add_argument("--config-out", default=None)
    p.add_argument("--scores-out", default=None)
    p.add_argument("--out-dir", default=str(REPO_ROOT / "results"))
    args = p.parse_args()

    model, graph, dataset, metric, device = load_setup(args)
    examples = collect_examples(dataset.to_dataloader(batch_size=args.batch_size))
    print(f"examples={len(examples)} device={device} model={args.model} task={args.task}")

    out_dir = Path(args.out_dir)
    circuit_root = out_dir / "bench_circuits"

    if args.only is not None:
        runner = make_runner(args.only, model, graph, dataset, metric, examples, args)
        result, (scores, stats) = measure(args.only, runner, warmup=args.warmup)
        save_circuit(graph, circuit_root, args.only, args)
        print(f"{args.only}: {result.wall_s:.3f}s peak_vram={result.peak_vram_bytes}")
        extra = cell_details(args, len(examples))
        extra["config"] = args.only
        extra["batch_stats"] = stats
        if args.scores_out:
            scores_path = Path(args.scores_out)
            scores_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(scores.cpu(), scores_path)
        config_out = (
            Path(args.config_out) if args.config_out else out_dir / f"config_{args.only}.json"
        )
        save_results(config_out, [result], extra=extra)
        print(f"wrote {config_out}")
        return

    records: list[BenchResult] = []
    details = cell_details(args, len(examples))
    details["configs"] = {}
    ref_scores = None
    for name in CONFIGS:
        runner = make_runner(name, model, graph, dataset, metric, examples, args)
        result, (scores, stats) = measure(name, runner, warmup=args.warmup)
        save_circuit(graph, circuit_root, name, args)
        records.append(result)
        info = {
            "wall_s": result.wall_s,
            "peak_vram_bytes": result.peak_vram_bytes,
            "batch_stats": stats,
        }
        if name == "reference":
            ref_scores = scores
        else:
            parity = parity_metrics(ref_scores, scores)
            info["speedup_vs_reference"] = records[0].wall_s / result.wall_s
            info["parity_vs_reference"] = parity
            info["batch_stats"] = stats
            print(
                f"{name}: {result.wall_s:.3f}s cos={parity['cosine_similarity']:.6f} "
                f"max_err={parity['max_abs_err']:.3e}"
            )
        details["configs"][name] = info

    out_path = out_dir / f"benchmark_{args.model}_{args.task}.json"
    save_results(out_path, records, extra=details)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
