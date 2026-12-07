"""validate relevance patching against exact activation patching.

paper protocol on ioi. node scores come from attribution patching and
from relevance patching. exact scores come from patching clean acts
into a corrupted run one node at a time. pearson correlation per
component class tells whether the relevance coefficients track the
exact effects better than plain gradients do.

component classes here are mlp outputs, attention outputs, and
residual stream outputs after each block. scores are means over
examples per node, matching how the paper reports the correlation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import torch
from bench_folded import load_setup

from ragpatch.batching import length_grouped_batches
from ragpatch.mib_engine import collect_examples, pair_token_lengths
from ragpatch.relp import relp_hooks


def capture_acts(model, tokens, mask, names):
    store = {}

    def make_hook(name):
        def hook_fn(acts, hook):
            store[name] = acts.detach().clone()

        return hook_fn

    hooks = [(name, make_hook(name)) for name in names]
    with torch.inference_mode(), model.hooks(fwd_hooks=hooks):
        logits = model(tokens, attention_mask=mask)
    return store, logits


def backward_grads(
    model,
    tokens,
    mask,
    clean_logits,
    lengths,
    labels,
    metric_loss,
    names,
    use_relp,
    detach_pattern=False,
):
    grads = {}

    def make_hook(name):
        def hook_fn(g, hook):
            grads[name] = g.detach().clone()

        return hook_fn

    hooks = [(name, make_hook(name)) for name in names]
    ctx = relp_hooks(model, detach_pattern=detach_pattern) if use_relp else nullcontext()
    with ctx, model.hooks(bwd_hooks=hooks):
        logits = model(tokens, attention_mask=mask)
        loss = metric_loss(logits, clean_logits, lengths, labels)
        loss.backward()
    return grads


def pearson(a, b):
    a_t = torch.tensor(a, dtype=torch.float64)
    b_t = torch.tensor(b, dtype=torch.float64)
    a_c = a_t - a_t.mean()
    b_c = b_t - b_t.mean()
    denom = a_c.norm() * b_c.norm()
    return float((a_c @ b_c) / denom) if denom > 0 else 0.0


def spearman(a, b):
    def ranks(v):
        order = torch.argsort(torch.tensor(v, dtype=torch.float64))
        return torch.argsort(order).double().tolist()

    return pearson(ranks(a), ranks(b))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mib-path", default=str(REPO_ROOT / "third_party" / "MIB-circuit-track"))
    p.add_argument("--eap-path", default=str(REPO_ROOT / "third_party" / "EAP-IG" / "src"))
    p.add_argument("--model", default="gpt2")
    p.add_argument("--task", default="ioi")
    p.add_argument("--split", default="train")
    p.add_argument("--num-examples", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--pattern-detach", action="store_true")
    p.add_argument("--out-dir", default=str(REPO_ROOT / "results"))
    args = p.parse_args()

    model, graph, dataset, _metric_loss, device = load_setup(args)

    from eap.utils import tokenize_plus
    from MIB_circuit_track.metrics import get_metric

    metric_plain = get_metric("logit_diff", args.task, model.tokenizer, model)
    examples = collect_examples(dataset.to_dataloader(batch_size=args.batch_size))
    lengths = pair_token_lengths(model, examples)
    batches = length_grouped_batches(lengths, args.batch_size)
    n_layers = model.cfg.n_layers

    # resid_post is excluded on purpose. patching the whole residual
    # stream at any layer into a corrupted run recovers the full
    # metric at every layer, so exact scores come out constant and
    # the correlation is undefined. the paper reads residual effects
    # at a single position instead.
    classes = {
        "mlp_out": [f"blocks.{lyr}.hook_mlp_out" for lyr in range(n_layers)],
        "attn_out": [f"blocks.{lyr}.hook_attn_out" for lyr in range(n_layers)],
    }
    all_names = [name for names in classes.values() for name in names]
    print(f"examples={len(examples)} batches={len(batches)} nodes={len(all_names)}")

    def batch_data(idx):
        clean = [examples[i][0] for i in idx]
        corrupted = [examples[i][1] for i in idx]
        labels = [examples[i][2] for i in idx]
        ct, cmask, clen, _ = tokenize_plus(model, clean)
        xt, xmask, xlen, _ = tokenize_plus(model, corrupted)
        return clean, corrupted, labels, ct, cmask, clen, xt, xmask, xlen

    def run_backward_method(use_relp):
        scores = {name: 0.0 for name in all_names}
        for idx in batches:
            _, _, labels, ct, cmask, clen, xt, xmask, _ = batch_data(idx)
            clean_acts, clean_logits = capture_acts(model, ct, cmask, all_names)
            corr_acts, _ = capture_acts(model, xt, xmask, all_names)
            # metric gradient, not loss gradient. scores then read as
            # (clean minus corrupt) times metric gradient, so a perfect
            # tracker correlates at positive one with exact effects.
            grads = backward_grads(
                model,
                ct,
                cmask,
                clean_logits,
                clen,
                labels,
                metric_plain,
                all_names,
                use_relp,
                detach_pattern=args.pattern_detach,
            )
            for name in all_names:
                diff = clean_acts[name] - corr_acts[name]
                scores[name] += float((diff * grads[name]).sum())
        return {name: value / len(examples) for name, value in scores.items()}

    def sync_time(fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        return out, time.perf_counter() - t0

    atp_scores, atp_time = sync_time(lambda: run_backward_method(False))
    relp_scores, relp_time = sync_time(lambda: run_backward_method(True))

    def run_exact(direction):
        # denoising patches the clean act into the corrupted run and
        # reports the metric gain. noising patches the corrupt act into
        # the clean run and reports the metric loss. the gradient in
        # both estimators sits at the clean run, so noising is the
        # target their first order term actually approximates.
        exact = {name: 0.0 for name in all_names}
        for idx in batches:
            _, _, labels, ct, cmask, clen, xt, xmask, _ = batch_data(idx)
            clean_acts, clean_logits = capture_acts(model, ct, cmask, all_names)
            corr_acts, corr_logits = capture_acts(model, xt, xmask, all_names)
            if direction == "denoising":
                run_tokens, run_mask, source, base_logits = xt, xmask, clean_acts, corr_logits
            else:
                run_tokens, run_mask, source, base_logits = ct, cmask, corr_acts, clean_logits
            base = float(
                metric_plain(base_logits, clean_logits, clen, labels, mean=True, loss=False)
            )
            for name in all_names:

                def patch_hook(acts, hook, value=source[name]):
                    return value

                with torch.inference_mode(), model.hooks(fwd_hooks=[(name, patch_hook)]):
                    patched = model(run_tokens, attention_mask=run_mask)
                value = float(
                    metric_plain(patched, clean_logits, clen, labels, mean=True, loss=False)
                )
                delta = value - base if direction == "denoising" else base - value
                exact[name] += delta * len(idx)
        return {name: value / len(examples) for name, value in exact.items()}

    exact_scores, exact_time = sync_time(lambda: run_exact("denoising"))
    noising_scores, _ = sync_time(lambda: run_exact("noising"))

    report = {
        "model": args.model,
        "task": args.task,
        "num_examples": len(examples),
        "batch_size": args.batch_size,
        "atp_time_s": atp_time,
        "relp_time_s": relp_time,
        "exact_time_s": exact_time,
        "classes": {},
    }
    for class_name, names in classes.items():
        atp_vec = [atp_scores[n] for n in names]
        relp_vec = [relp_scores[n] for n in names]
        exact_vec = [exact_scores[n] for n in names]
        noising_vec = [noising_scores[n] for n in names]
        corr_atp = pearson(atp_vec, exact_vec)
        corr_relp = pearson(relp_vec, exact_vec)
        # with a dozen nodes one large effect can carry pearson alone, so
        # the report also keeps rank correlation and pearson with the
        # largest exact node dropped.
        top = max(range(len(names)), key=lambda i: abs(noising_vec[i]))
        keep = [i for i in range(len(names)) if i != top]
        robust = {}
        for label, vec in (("atp", atp_vec), ("relp", relp_vec)):
            robust[label] = {
                "pearson_noising": pearson(vec, noising_vec),
                "spearman_noising": spearman(vec, noising_vec),
                "pearson_noising_without_top": pearson(
                    [vec[i] for i in keep], [noising_vec[i] for i in keep]
                ),
            }
        report["classes"][class_name] = {
            "n_nodes": len(names),
            "pearson_atp": corr_atp,
            "pearson_relp": corr_relp,
            "top_node": names[top],
            "robust": robust,
            "atp_scores": atp_vec,
            "relp_scores": relp_vec,
            "exact_scores": exact_vec,
            "exact_noising_scores": noising_vec,
        }
        print(f"{class_name}: denoising pearson atp={corr_atp:.3f} relp={corr_relp:.3f}")
        for label, stats in robust.items():
            print(
                f"{class_name}: {label} noising pearson={stats['pearson_noising']:.3f} "
                f"spearman={stats['spearman_noising']:.3f} "
                f"without_top={stats['pearson_noising_without_top']:.3f}"
            )
    print(f"times atp={atp_time:.2f}s relp={relp_time:.2f}s exact={exact_time:.2f}s")

    out = Path(args.out_dir) / f"relp_validation_{args.model}_{args.task}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
