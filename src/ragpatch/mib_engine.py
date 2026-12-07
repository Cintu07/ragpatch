"""folded eap ig over real mib hooks.

the reference get_scores_eap_ig in the eap ig repo walks ig steps in
a python loop. each step is one forward pass and one backward pass at
the batch size the caller picked. this file does the same sum with the
steps folded into the batch axis. one forward pass and one backward
pass cover every step in a chunk, and the backward hooks sum over the
folded rows on their own. the only change needed after that is the
same division the reference does at the end.

batches can also get grouped by token length before any of this runs.
that part is in batching.py and it removes most padding waste when a
dataset mixes short prompts with long ones. grouping only reorders
examples inside the sum, so the scores stay put up to float order.

the eap ig imports happen inside the function. a caller has to add the
mib checkout and the eap ig source folder to sys.path first, the same
way run_baseline.py does.
"""

from __future__ import annotations

from typing import Any

import torch

from .batching import batch_stats, length_grouped_batches, sequential_batches
from .ig import plan_step_chunks


def collect_examples(dataloader) -> list[tuple[str, str, Any]]:
    """pull (clean, corrupted, label) triples out of a mib dataloader."""
    examples: list[tuple[str, str, Any]] = []
    for clean, corrupted, labels in dataloader:
        for c, x, lab in zip(clean, corrupted, labels, strict=True):
            examples.append((c, x, lab))
    return examples


def pair_token_lengths(model, examples) -> list[int]:
    """token length per example pair, counting the bos token to come."""
    tokenizer = model.tokenizer
    clean_texts = [c for c, _, _ in examples]
    corrupt_texts = [x for _, x, _ in examples]
    clean_ids = tokenizer(clean_texts, add_special_tokens=False)["input_ids"]
    corrupt_ids = tokenizer(corrupt_texts, add_special_tokens=False)["input_ids"]
    return [max(len(c), len(x)) + 1 for c, x in zip(clean_ids, corrupt_ids, strict=True)]


def make_batches(
    lengths: list[int],
    batch_size: int,
    grouped: bool,
    max_tokens: int | None = None,
) -> list[list[int]]:
    """index batches, grouped by length or plain sequential."""
    if grouped:
        return length_grouped_batches(lengths, batch_size, max_tokens=max_tokens)
    return sequential_batches(len(lengths), batch_size)


def _auto_max_rows(
    model, n_pos: int, batch_size_now: int, total_vram_bytes: int | None = None
) -> int:
    """pick one folded row cap from card size and model shape.

    backward saved activations grow with rows times positions times
    layers times width. the factor below is a rough bytes per unit
    number fitted on the measured cells in docs/results.md. callers
    pass the longest prompt length in the whole run, so one cap covers
    every batch. a single cap matters because varying the cap per
    batch changes allocation shapes constantly and the measured folded
    time blew up five fold even though peak memory went down. the
    result rounds up to a whole number of steps at the current batch
    size and never drops below one step.
    """
    if total_vram_bytes is None:
        if not torch.cuda.is_available():
            return 40
        total_vram_bytes = torch.cuda.get_device_properties(model.cfg.device).total_memory
    budget = 0.55 * total_vram_bytes
    per_row = 1000 * n_pos * model.cfg.n_layers * model.cfg.d_model
    rows = int(budget // max(per_row, 1))
    rows = max(batch_size_now, rows)
    steps_of = -(-rows // batch_size_now)
    return steps_of * batch_size_now


def attribute_eap_ig_folded(
    model,
    graph,
    examples,
    metric,
    steps: int = 5,
    batch_size: int = 20,
    grouped: bool = True,
    max_rows: int | None = None,
    max_tokens: int | None = None,
):
    """eap ig scores with steps folded into the batch axis.

    writes the scores into graph.scores the way the reference attribute
    function does, and returns a stats dict with the token accounting
    for the batching that got used. parity with the reference is the
    caller job to check, and bench_folded.py does exactly that.
    """
    from eap.utils import make_hooks_and_matrices, tokenize_plus

    if steps <= 0:
        raise ValueError("steps must be positive")
    lengths = pair_token_lengths(model, examples)
    # max_rows given by the caller wins. otherwise one cap for the
    # whole run comes from the longest prompt. see _auto_max_rows.
    if max_rows is None:
        max_rows = _auto_max_rows(model, max(lengths), batch_size)
    batches = make_batches(lengths, batch_size, grouped, max_tokens=max_tokens)
    stats = batch_stats(lengths, batches)

    device = model.cfg.device
    scores = torch.zeros((graph.n_forward, graph.n_backward), device=device, dtype=model.cfg.dtype)
    input_index = graph.forward_index(graph.nodes["input"])
    caps_used: list[int] = []

    for batch_idx in batches:
        batch_size_now = len(batch_idx)
        clean = [examples[i][0] for i in batch_idx]
        corrupted = [examples[i][1] for i in batch_idx]
        labels = [examples[i][2] for i in batch_idx]

        clean_tokens, attention_mask, input_lengths, n_pos = tokenize_plus(model, clean)
        corrupted_tokens, _, _, n_pos_corrupted = tokenize_plus(model, corrupted)
        if n_pos != n_pos_corrupted:
            raise ValueError("clean and corrupted lengths must match")

        hooks, activation_difference = make_hooks_and_matrices(
            model, graph, batch_size_now, n_pos, scores
        )
        fwd_hooks_corrupted, fwd_hooks_clean, _ = hooks

        with torch.inference_mode():
            with model.hooks(fwd_hooks=fwd_hooks_corrupted):
                model(corrupted_tokens, attention_mask=attention_mask)
            input_corrupt = activation_difference[:, :, input_index].clone()
            with model.hooks(fwd_hooks=fwd_hooks_clean):
                clean_logits = model(clean_tokens, attention_mask=attention_mask)
            # the clean run subtracted clean acts, so input_clean is the
            # clean side of the interpolation path
            input_clean = input_corrupt - activation_difference[:, :, input_index]

        cap = max_rows
        caps_used.append(cap)
        for step_start, step_end in plan_step_chunks(steps, batch_size_now, cap):
            chunk_steps = step_end - step_start
            rows = chunk_steps * batch_size_now
            folded_hooks, folded_difference = make_hooks_and_matrices(
                model, graph, rows, n_pos, scores
            )
            bwd_hooks = folded_hooks[2]
            with torch.no_grad():
                folded_difference.copy_(activation_difference.repeat(chunk_steps, 1, 1, 1))
            corrupt_rep = input_corrupt.repeat(chunk_steps, 1, 1)
            clean_rep = input_clean.repeat(chunk_steps, 1, 1)
            alphas = torch.tensor(
                [(step_start + j) / steps for j in range(chunk_steps)],
                device=device,
                dtype=model.cfg.dtype,
            )
            row_alphas = alphas.repeat_interleave(batch_size_now)

            def interpolation_hook(
                acts, hook, _c=corrupt_rep, _d=clean_rep - corrupt_rep, _a=row_alphas
            ):
                new_input = _c + _a.view(-1, 1, 1) * _d
                new_input.requires_grad = True
                return new_input

            tokens_rep = clean_tokens.repeat(chunk_steps, 1)
            mask_rep = attention_mask.repeat(chunk_steps, 1)
            lengths_rep = input_lengths.repeat(chunk_steps)
            logits_rep = clean_logits.repeat(chunk_steps, 1, 1)
            labels_rep = labels * chunk_steps

            with model.hooks(
                fwd_hooks=[(graph.nodes["input"].out_hook, interpolation_hook)],
                bwd_hooks=bwd_hooks,
            ):
                logits = model(tokens_rep, attention_mask=mask_rep)
                # the reference backs up a mean over the batch for each
                # step. keep that scale per step inside a folded chunk by
                # summing per row scores and dividing by the batch size
                # only. averaging over folded rows instead would weight
                # chunks by their step count and break parity.
                try:
                    per_row = metric(logits, logits_rep, lengths_rep, labels_rep, mean=False)
                except TypeError:
                    metric_value = metric(logits, logits_rep, lengths_rep, labels_rep)
                else:
                    if per_row.ndim > 0:
                        metric_value = per_row.sum() / batch_size_now
                    else:
                        metric_value = per_row
                metric_value.backward()

    total_items = len(examples)
    scores /= total_items
    scores /= steps
    graph.scores[:] = scores.to(graph.scores.device)

    return {
        "n_examples": stats.n_examples,
        "n_batches": stats.n_batches,
        "ragged_tokens": stats.ragged_tokens,
        "padded_tokens": stats.padded_tokens,
        "padding_waste_fraction": stats.padding_waste_fraction,
        "grouped": grouped,
        "steps": steps,
        "batch_size": batch_size,
        "max_rows": max_rows,
        "caps_used": caps_used,
    }


def attribute_relp(
    model,
    graph,
    examples,
    metric,
    batch_size: int = 20,
    grouped: bool = True,
    max_tokens: int | None = None,
):
    """relevance patching edge scores with one backward pass.

    capture passes build the clean minus corrupt activation difference
    exactly like the folded engine. one clean backward pass then runs
    under the lrp detach tricks from relp.py, so the backward hooks
    accumulate propagation coefficients instead of plain gradients.
    linear layers keep the zero rule, which matches gradient times
    input, so the only changes sit in the norm, activation, and
    attention rules.

    scaling matches the folded engine with steps set to one. the
    metric mean over the batch sets the gradient scale and the final
    division goes by the example count only.
    """
    from eap.utils import make_hooks_and_matrices, tokenize_plus

    from .relp import relp_hooks

    lengths = pair_token_lengths(model, examples)
    batches = make_batches(lengths, batch_size, grouped, max_tokens=max_tokens)
    stats = batch_stats(lengths, batches)

    device = model.cfg.device
    scores = torch.zeros((graph.n_forward, graph.n_backward), device=device, dtype=model.cfg.dtype)

    for batch_idx in batches:
        batch_size_now = len(batch_idx)
        clean = [examples[i][0] for i in batch_idx]
        corrupted = [examples[i][1] for i in batch_idx]
        labels = [examples[i][2] for i in batch_idx]

        clean_tokens, attention_mask, input_lengths, n_pos = tokenize_plus(model, clean)
        corrupted_tokens, _, _, n_pos_corrupted = tokenize_plus(model, corrupted)
        if n_pos != n_pos_corrupted:
            raise ValueError("clean and corrupted lengths must match")

        hooks, activation_difference = make_hooks_and_matrices(
            model, graph, batch_size_now, n_pos, scores
        )
        fwd_hooks_corrupted, fwd_hooks_clean, bwd_hooks = hooks

        with torch.inference_mode():
            with model.hooks(fwd_hooks=fwd_hooks_corrupted):
                model(corrupted_tokens, attention_mask=attention_mask)
            with model.hooks(fwd_hooks=fwd_hooks_clean):
                clean_logits = model(clean_tokens, attention_mask=attention_mask)

        with relp_hooks(model), model.hooks(bwd_hooks=bwd_hooks):
            logits = model(clean_tokens, attention_mask=attention_mask)
            metric_value = metric(logits, clean_logits, input_lengths, labels)
            metric_value.backward()

    scores /= len(examples)
    graph.scores[:] = scores.to(graph.scores.device)

    return {
        "n_examples": stats.n_examples,
        "n_batches": stats.n_batches,
        "ragged_tokens": stats.ragged_tokens,
        "padded_tokens": stats.padded_tokens,
        "padding_waste_fraction": stats.padding_waste_fraction,
        "grouped": grouped,
        "steps": 1,
        "batch_size": batch_size,
        "method": "relp",
    }
