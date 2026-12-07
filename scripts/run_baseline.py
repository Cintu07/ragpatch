"""time the mib reference attribution path. this is the week 1 job.

the default mode loads a mib model and task, runs the reference eap
or eap ig code as it ships, and records wall time plus peak vram. that
table is the baseline. every later speedup in this repo is a ratio
against it.

the selftest mode runs on cpu. it checks loop parity against folded
scoring on synthetic tensors and writes a smoke file. smoke numbers
are not results and the file says so.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# local imports come after the path fix on purpose. the src folder is
# not installed in a bare checkout.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch

from raggedpatch.bench import hardware_info, measure, save_results


def run_selftest(out: Path) -> None:
    from raggedpatch.scoring import scores_step_folded, scores_step_loop

    torch.manual_seed(0)
    B, P, D, S = 8, 32, 64, 5
    act_diff = torch.randn(B, P, D)
    grads = torch.randn(S, B, P, D)

    loop_result, loop_out = measure(
        "synthetic_step_loop_cpu", lambda: scores_step_loop(act_diff, grads), warmup=2
    )
    folded_result, folded_out = measure(
        "synthetic_step_folded_cpu",
        lambda: scores_step_folded(act_diff, grads.reshape(S * B, P, D)),
        warmup=2,
    )
    max_err = (loop_out - folded_out).abs().max().item()
    ok = torch.allclose(loop_out, folded_out, atol=1e-5)
    print(f"parity allclose={ok} max_abs_err={max_err:.3e}")
    print(f"loop   : {loop_result.wall_s:.4f}s")
    print(f"folded : {folded_result.wall_s:.4f}s")

    extra = {
        "mode": "selftest smoke on cpu",
        "warning": "synthetic cpu tensors. not a headline result. the "
        "real baseline needs the gpu env in docs/env_setup.md.",
        "parity_allclose": bool(ok),
        "parity_max_abs_err": max_err,
        "hardware": hardware_info(),
    }
    save_results(out, [loop_result, folded_result], extra=extra)
    print(f"wrote {out}")


def run_real_baseline(args) -> None:
    from functools import partial

    mib_path = Path(args.mib_path)
    eap_src = Path(args.eap_path)
    for p in (mib_path, eap_src):
        if not p.exists():
            raise SystemExit(
                f"path not found: {p}\nclone mib and eap ig first. see docs/env_setup.md"
            )
    sys.path.insert(0, str(mib_path))
    sys.path.insert(0, str(eap_src))

    try:
        from transformer_lens import HookedTransformer
    except ImportError as e:
        raise SystemExit(
            "transformer_lens is not installed here.\n"
            "set up the gpu env first. see docs/env_setup.md"
        ) from e

    from eap.attribute import attribute
    from eap.graph import Graph
    from MIB_circuit_track.dataset import HFEAPDataset
    from MIB_circuit_track.metrics import get_metric
    from MIB_circuit_track.utils import MODEL_NAME_TO_FULLNAME, TASKS_TO_HF_NAMES

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} model={args.model} task={args.task} method={args.method}")

    full_name = MODEL_NAME_TO_FULLNAME[args.model]
    dtype = torch.bfloat16 if args.model in ("qwen2.5", "gemma2", "llama3") else None
    kwargs = {"attn_implementation": "eager"}
    if dtype is not None:
        kwargs["torch_dtype"] = dtype
    model = HookedTransformer.from_pretrained(full_name, **kwargs)
    model.cfg.use_split_qkv_input = True
    model.cfg.use_attn_result = True
    model.cfg.use_hook_mlp_in = True
    model.cfg.ungroup_grouped_query_attention = True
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
    dataloader = dataset.to_dataloader(batch_size=args.batch_size)
    metric = get_metric("logit_diff", args.task, model.tokenizer, model)
    attribution_metric = partial(metric, mean=True, loss=True)

    def _run():
        attribute(
            model,
            graph,
            dataloader,
            attribution_metric,
            args.method,
            args.ablation,
            ig_steps=args.ig_steps,
            intervention_dataloader=dataloader,
        )
        return graph.scores.clone()

    result, _scores = measure(
        f"reference_{args.method}_{args.model}_{args.task}",
        _run,
        warmup=0,
        device=device,
    )
    result.extra = {
        "model": args.model,
        "model_full_name": full_name,
        "task": args.task,
        "method": args.method,
        "ablation": args.ablation,
        "split": args.split,
        "batch_size": args.batch_size,
        "num_examples": args.num_examples,
        "ig_steps": args.ig_steps,
        "note": "reference mib code, timed unmodified. this is the "
        "denominator for every speedup claim in this repo.",
    }
    print(f"{result.name}: {result.wall_s:.3f}s peak_vram={result.peak_vram_bytes}")

    out_dir = Path(args.out_dir)
    circuit_dir = out_dir / "circuits_reference" / f"{args.task}_{args.model}"
    circuit_dir.mkdir(parents=True, exist_ok=True)
    graph.to_json(str(circuit_dir / "importances.json"))
    save_results(out_dir / "baseline.json", [result])
    print(f"wrote {out_dir / 'baseline.json'} and {circuit_dir / 'importances.json'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selftest", action="store_true", help="cpu parity smoke test")
    p.add_argument("--mib-path", default=str(REPO_ROOT / "third_party" / "MIB-circuit-track"))
    p.add_argument("--eap-path", default=str(REPO_ROOT / "third_party" / "EAP-IG" / "src"))
    p.add_argument("--model", default="gpt2")
    p.add_argument("--task", default="ioi")
    p.add_argument("--method", default="EAP-IG-inputs")
    p.add_argument("--ablation", default="patching")
    p.add_argument("--split", default="train")
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--num-examples", type=int, default=100)
    p.add_argument("--ig-steps", type=int, default=5)
    p.add_argument("--out-dir", default=str(REPO_ROOT / "results"))
    args = p.parse_args()

    if args.selftest:
        run_selftest(Path(args.out_dir) / "smoke.json")
    else:
        run_real_baseline(args)


if __name__ == "__main__":
    main()
