"""eap ig with deferred edge scoring and a lean transformerlens layout.

three changes to how the reference computes the same sum.

deferred scoring. the reference scores edges inside its backward
hooks, one einsum of the whole activation difference against each
node's gradient. that difference is the same at every ig step, so

    sum over steps of diff . grad_step  =  diff . (sum over steps of grad_step)

the hooks here only add gradients, summed over steps, into a buffer g
of shape [examples, pos, backward nodes, d_model], and one einsum of
diff against g scores every edge after the backward pass. a mask
keeps the block of cells the reference writes.

fused attention output. eap ig needs each head's output on its own,
so the mib setup turns on use_attn_result. transformerlens then builds
the per head result as (z * w).sum(-2), a [batch, pos, head, d_head,
d_model] temporary that is 64 times the size of its answer on gpt2.
with the flag off attention runs one linear layer, and the per head
outputs come from hook_z through one einsum against w_o, only where
the activation difference needs them.

lean qkv inputs. edges into a head's query, key and value need the
gradient at that head's own copy of the residual stream, so the mib
setup turns on use_split_qkv_input and transformerlens copies the
residual once per head for each of q, k and v. those gradients follow
from the ordinary ones. with x the residual, n the folded norm and w
the head's weight matrix,

    grad at head h's input  =  n backward (grad at q_h  @  w_q[h] transposed)

and the folded norms of gpt2 and qwen have short closed form
backward passes. so the forward runs without the copies and the
hooks on hook_q, hook_k and hook_v rebuild each head's input gradient.

the physical batch is separate from the logical one too. the
reference averages its metric over each dataloader batch, which sets
the scale of every example's gradient. each row here carries the
weight 1 / (size of its logical batch), so a pass can hold as many
examples as fit on the card and the scores still match.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch

from .batching import batch_stats, length_grouped_batches, sequential_batches
from .ig import plan_step_chunks
from .mib_engine import pair_token_lengths

LAYOUTS = ("reference", "fused", "lean")


def _backward_points(graph) -> list[tuple[str, Any, int]]:
    """(hook name, backward index, prev index) for every scored node.

    the order and the indices follow make_hooks_and_matrices in the
    eap ig code, so the scores land in the same cells.
    """
    points = []
    for layer in range(graph.cfg["n_layers"]):
        node = graph.nodes[f"a{layer}.h0"]
        prev = graph.prev_index(node)
        for i, letter in enumerate("qkv"):
            points.append((node.qkv_inputs[i], graph.backward_index(node, qkv=letter), prev))
        node = graph.nodes[f"m{layer}"]
        points.append((node.in_hook, graph.backward_index(node), graph.prev_index(node)))
    node = graph.nodes["logits"]
    points.append((node.in_hook, graph.backward_index(node), graph.prev_index(node)))
    return points


def causal_mask(graph, device) -> torch.Tensor:
    """[n_forward, n_backward] mask of the cells the reference writes."""
    mask = torch.zeros((graph.n_forward, graph.n_backward), dtype=torch.bool, device=device)
    for _, bwd_index, prev in _backward_points(graph):
        mask[:prev, bwd_index] = True
    return mask


def example_weights(n_examples: int, logical_batch_size: int) -> list[float]:
    """per example weight from the reference dataloader batches.

    the reference takes the metric mean over each batch it is handed,
    so an example in a batch of five carries a gradient scaled by one
    fifth. the mib dataloader batches sequentially without shuffling.
    """
    weights = [0.0] * n_examples
    for batch in sequential_batches(n_examples, logical_batch_size):
        for i in batch:
            weights[i] = 1.0 / len(batch)
    return weights


def norm_backward(
    upstream: torch.Tensor, normalized: torch.Tensor, scale: torch.Tensor, centered: bool
) -> torch.Tensor:
    """input gradient of a folded layernorm or rmsnorm.

    layernormpre computes x_c = x - mean(x) and returns x_c / scale with
    scale = sqrt(mean(x_c ** 2) + eps). rmsnormpre skips the centring.
    the derivative of scale is x_c / (d * scale) whatever eps is, so
    with u the upstream gradient and xh the normalized output

        layernorm  (u - mean(u) - xh * mean(u * xh)) / scale
        rmsnorm    (u - xh * mean(u * xh)) / scale

    normalized and scale broadcast against upstream, which may carry an
    extra head axis before the last one.
    """
    proj = (upstream * normalized).mean(-1, keepdim=True)
    out = upstream - normalized * proj
    if centered:
        out = out - upstream.mean(-1, keepdim=True)
    return out / scale


def _norm_kind(model) -> bool:
    """true for layernormpre, false for rmsnormpre. other norms need the split layout."""
    kind = type(model.blocks[0].ln1).__name__
    if kind == "LayerNormPre":
        return True
    if kind == "RMSNormPre":
        return False
    raise ValueError(f"lean layout needs a folded norm, got {kind}. use layout='fused'")


@contextmanager
def transformer_layout(model, layout: str):
    """switch the transformerlens flags a layout needs and restore them after."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    if any(block.attn.cfg is not model.cfg for block in model.blocks):
        raise RuntimeError("attention layers do not share the model config")
    before = (model.cfg.use_attn_result, model.cfg.use_split_qkv_input)
    if layout in ("fused", "lean"):
        model.cfg.use_attn_result = False
    if layout == "lean":
        _norm_kind(model)
        model.cfg.use_split_qkv_input = False
    try:
        yield
    finally:
        model.cfg.use_attn_result, model.cfg.use_split_qkv_input = before


@contextmanager
def frozen_weights(model, enabled: bool = True):
    """turn off weight gradients for the duration.

    transformerlens loads every parameter with requires_grad on, and
    the eap ig code leaves it on, so each backward pass also builds
    weight gradients that nothing reads. edge scores only need
    gradients with respect to activations, and those do not change.
    """
    flags = [(p, p.requires_grad) for p in model.parameters()] if enabled else []
    for p, _ in flags:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, flag in flags:
            p.requires_grad_(flag)


def last_token_logits(model, tokens, attention_mask, input_lengths):
    """logits at each row's last real token, shaped [rows, 1, vocab].

    the mib metrics read one position per row, at input_length - 1.
    running the blocks with stop_at_layer and applying the final norm
    and the unembedding to that position alone gives the same numbers
    as the full forward pass. on qwen2.5 the full logits tensor is
    [rows, pos, 151936], most of a pass's memory. pass the result to a
    metric with input lengths of one.
    """
    from transformer_lens.utilities import apply_softcap

    residual = model(tokens, attention_mask=attention_mask, stop_at_layer=model.cfg.n_layers)
    rows = torch.arange(residual.shape[0], device=residual.device)
    last = residual[rows, input_lengths.to(residual.device) - 1].unsqueeze(1)
    if model.cfg.normalization_type is not None:
        last = model.ln_final(last)
    return apply_softcap(model.unembed(last), model.cfg.output_logits_soft_cap)


def head_output_hooks(model, graph, fwd_hooks, diff, add: bool):
    """swap the hook_result capture hooks for hook_z ones.

    the reference adds or subtracts each head's result into diff at the
    head's forward slice. the replacement computes the same result as
    one einsum of z against w_o. the output bias is left out, as it is
    in hook_result.
    """
    result_hooks = {graph.nodes[f"a{layer}.h0"].out_hook for layer in range(model.cfg.n_layers)}
    kept = [(name, fn) for name, fn in fwd_hooks if name not in result_hooks]
    sign = 1.0 if add else -1.0

    def make(layer):
        index = graph.forward_index(graph.nodes[f"a{layer}.h0"])
        w_o = model.blocks[layer].attn.W_O

        def hook(z, hook):
            result = torch.einsum("bphd,hdm->bphm", z.detach(), w_o.to(z.dtype))
            diff[:, :, index] += sign * result.to(diff.dtype)

        return hook

    kept += [(f"blocks.{layer}.attn.hook_z", make(layer)) for layer in range(model.cfg.n_layers)]
    return kept


def attribute_eap_ig_deferred(
    model,
    graph,
    examples,
    metric,
    steps: int = 5,
    batch_size: int = 5,
    examples_per_pass: int | None = None,
    max_rows: int | None = None,
    grouped: bool = True,
    score_dtype: torch.dtype = torch.float32,
    layout: str = "lean",
    memory_fraction: float = 0.8,
    freeze_weights: bool = True,
    trim_logits: bool = True,
    weights: list[float] | None = None,
):
    """eap ig scores, the same sum as the reference, scored once per pass.

    batch_size is the logical batch of the reference run whose scale
    the scores should match. examples_per_pass fixes how many examples
    share a pass. left as none on a cuda device, a probe pass on the
    longest prompts measures the bytes each padded token costs, and the
    remaining passes are packed by length to memory_fraction of the
    free memory, see plan_passes. that mode always groups by length. on
    a cpu device none means passes of 20. max_rows caps examples times steps in one backward
    pass, and the steps get split into chunks above it. layout picks
    the transformerlens layout, see the module docstring.
    freeze_weights and trim_logits switch off frozen_weights and
    last_token_logits, for measuring what each one buys. weights, one
    per example, replace the ones batch_size implies. attribute passes
    the weights of the dataloader batches it was given.
    """
    if steps <= 0:
        raise ValueError("steps must be positive")
    with transformer_layout(model, layout), frozen_weights(model, freeze_weights):
        engine = _Engine(model, graph, examples, metric, steps, batch_size, score_dtype, layout)
        engine.trim_logits = trim_logits
        if weights is not None:
            if len(weights) != len(examples):
                raise ValueError("need one weight per example")
            engine.weights = list(weights)
        lengths = engine.lengths
        if examples_per_pass is None and not str(engine.device).startswith("cuda"):
            examples_per_pass = 20
        if examples_per_pass is not None:
            if grouped:
                passes = length_grouped_batches(lengths, examples_per_pass)
            else:
                passes = sequential_batches(len(lengths), examples_per_pass)
            for idx in passes:
                engine.run_pass(idx, max_rows)
            probe = None
        else:
            passes, probe = plan_and_run(engine, max_rows, memory_fraction)
        scores = engine.finish()
    graph.scores[:] = scores.to(graph.scores.dtype).to(graph.scores.device)

    stats = batch_stats(lengths, passes)
    return {
        "n_examples": stats.n_examples,
        "n_passes": stats.n_batches,
        "ragged_tokens": stats.ragged_tokens,
        "padded_tokens": stats.padded_tokens,
        "padding_waste_fraction": stats.padding_waste_fraction,
        "grouped": grouped,
        "steps": steps,
        "batch_size": batch_size,
        "examples_per_pass": examples_per_pass,
        "max_rows": max_rows,
        "layout": layout,
        "freeze_weights": freeze_weights,
        "trim_logits": trim_logits,
        "probe": probe,
        "pass_sizes": [len(p) for p in passes],
    }


def plan_passes(
    lengths: list[int], done: list[int], bytes_per_token: float, budget_bytes: float
) -> list[list[int]]:
    """length grouped passes for the examples not in done, under a token budget.

    memory in a pass grows with its padded tokens, so the budget is a
    token count. every pass runs all ig steps at once, which is why
    bytes_per_token already covers the steps.
    """
    skip = set(done)
    rest = [i for i in range(len(lengths)) if i not in skip]
    if not rest:
        return []
    rest_lengths = [lengths[i] for i in rest]
    cap = max(int(budget_bytes // max(bytes_per_token, 1.0)), max(rest_lengths))
    # pack once at the cap to learn how many passes it takes, then spread
    # the tokens evenly over that many passes. a short last pass costs a
    # whole pass of fixed overhead for a handful of examples.
    local = length_grouped_batches(rest_lengths, len(rest), max_tokens=cap)
    even = -(-batch_stats(rest_lengths, local).padded_tokens // len(local))
    for tokens in range(even, cap + 1, max(1, even // 50)):
        trial = length_grouped_batches(rest_lengths, len(rest), max_tokens=tokens)
        if len(trial) <= len(local):
            local = trial
            break
    return [[rest[j] for j in batch] for batch in local]


def plan_and_run(engine, max_rows, memory_fraction, probe_size: int = 4):
    """probe the longest prompts, then size every other pass from the result."""
    lengths = engine.lengths
    order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
    probe = order[: min(probe_size, len(order))]
    device = engine.device
    torch.cuda.synchronize(device)
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    engine.run_pass(probe, max_rows)
    torch.cuda.synchronize(device)
    used = torch.cuda.max_memory_allocated(device) - base
    probe_tokens = len(probe) * max(lengths[i] for i in probe)
    bytes_per_token = used / probe_tokens
    free, _ = torch.cuda.mem_get_info(device)
    cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    budget = memory_fraction * (free + cached)
    passes = plan_passes(lengths, probe, bytes_per_token, budget)
    for idx in passes:
        engine.run_pass(idx, max_rows)
    info = {
        "examples": len(probe),
        "bytes_per_token": bytes_per_token,
        "budget_bytes": budget,
    }
    return [probe, *passes], info


class _Engine:
    """state shared by every pass of one attribution run."""

    def __init__(self, model, graph, examples, metric, steps, batch_size, score_dtype, layout):
        self.model = model
        self.graph = graph
        self.examples = examples
        self.metric = metric
        self.steps = steps
        self.score_dtype = score_dtype
        self.layout = layout
        self.device = model.cfg.device
        self.lengths = pair_token_lengths(model, examples)
        self.weights = example_weights(len(examples), batch_size)
        self.points = _backward_points(graph)
        self.scores = torch.zeros(
            (graph.n_forward, graph.n_backward), device=self.device, dtype=score_dtype
        )
        self.input_index = graph.forward_index(graph.nodes["input"])
        self.trim_logits = True

    def logits(self, tokens, attention_mask, input_lengths):
        if self.trim_logits:
            return last_token_logits(self.model, tokens, attention_mask, input_lengths)
        return self.model(tokens, attention_mask=attention_mask)

    def finish(self) -> torch.Tensor:
        scores = self.scores * causal_mask(self.graph, self.device)
        return scores / len(self.examples) / self.steps

    def run_pass(self, idx, max_rows):
        from eap.utils import make_hooks_and_matrices, tokenize_plus

        model, graph, steps, device = self.model, self.graph, self.steps, self.device
        n = len(idx)
        clean = [self.examples[i][0] for i in idx]
        corrupted = [self.examples[i][1] for i in idx]
        labels = [self.examples[i][2] for i in idx]
        row_weight = torch.tensor(
            [self.weights[i] for i in idx], device=device, dtype=self.score_dtype
        )

        clean_tokens, attention_mask, input_lengths, n_pos = tokenize_plus(model, clean)
        corrupted_tokens, _, _, n_pos_corrupted = tokenize_plus(model, corrupted)
        if n_pos != n_pos_corrupted:
            raise ValueError("clean and corrupted lengths must match")

        # forward hooks from the reference fill diff = corrupt minus clean.
        # the scores argument only selects the non gemma layout.
        hooks, diff = make_hooks_and_matrices(model, graph, n, n_pos, self.scores)
        fwd_corrupted, fwd_clean, _ = hooks
        if not model.cfg.use_attn_result:
            fwd_corrupted = head_output_hooks(model, graph, fwd_corrupted, diff, add=True)
            fwd_clean = head_output_hooks(model, graph, fwd_clean, diff, add=False)
        with torch.inference_mode():
            with model.hooks(fwd_hooks=fwd_corrupted):
                model(corrupted_tokens, attention_mask=attention_mask)
            input_corrupt = diff[:, :, self.input_index].clone()
            with model.hooks(fwd_hooks=fwd_clean):
                clean_logits = self.logits(clean_tokens, attention_mask, input_lengths)
            input_clean = input_corrupt - diff[:, :, self.input_index]
        # trimmed logits hold one position per row, at index zero
        metric_lengths = torch.ones_like(input_lengths) if self.trim_logits else input_lengths

        g = torch.zeros(
            (n, n_pos, graph.n_backward, model.cfg.d_model), device=device, dtype=self.score_dtype
        )
        cap = max_rows if max_rows is not None else n * steps
        for step_start, step_end in plan_step_chunks(steps, n, cap):
            chunk = step_end - step_start
            stat_hooks, bwd_hooks = _gradient_hooks(
                model, self.points, g, chunk, n, self.score_dtype, self.layout
            )
            # the reference multiplies a python float by the difference,
            # which torch computes in the tensor's opmath type, fp32 for
            # bf16 and fp32 and fp64 for fp64, before one rounding. alphas
            # use that type here so the inputs match the reference bit for
            # bit. bf16 alphas would move 0.6 to 0.6016.
            opmath = torch.promote_types(torch.float32, model.cfg.dtype)
            alphas = torch.tensor(
                [(step_start + j) / steps for j in range(chunk)],
                device=device,
                dtype=opmath,
            ).repeat_interleave(n)
            corrupt_rep = input_corrupt.repeat(chunk, 1, 1)
            delta_rep = input_clean.repeat(chunk, 1, 1) - corrupt_rep

            def interpolation_hook(acts, hook, _c=corrupt_rep, _d=delta_rep, _a=alphas):
                step = (_a.view(-1, 1, 1) * _d.to(_a.dtype)).to(_c.dtype)
                new_input = _c + step
                new_input.requires_grad = True
                return new_input

            with model.hooks(
                fwd_hooks=[(graph.nodes["input"].out_hook, interpolation_hook), *stat_hooks],
                bwd_hooks=bwd_hooks,
            ):
                logits = self.logits(
                    clean_tokens.repeat(chunk, 1),
                    attention_mask.repeat(chunk, 1),
                    input_lengths.repeat(chunk),
                )
                try:
                    per_row = self.metric(
                        logits,
                        clean_logits.repeat(chunk, 1, 1),
                        metric_lengths.repeat(chunk),
                        labels * chunk,
                        mean=False,
                    )
                except TypeError as err:
                    raise TypeError(
                        "the metric must take mean=False and return one value per row, "
                        "as the mib metrics do"
                    ) from err
                if per_row.shape != (chunk * n,):
                    raise ValueError(
                        f"metric returned shape {tuple(per_row.shape)}, need ({chunk * n},)"
                    )
                (per_row.to(self.score_dtype) * row_weight.repeat(chunk)).sum().backward()

        # one contraction over examples, positions and width scores every
        # edge. it runs a few examples at a time so the permuted copies
        # einsum makes stay near 256 mb.
        per_example = n_pos * (graph.n_forward + graph.n_backward) * model.cfg.d_model * 4
        step = max(1, (256 << 20) // per_example)
        for i in range(0, n, step):
            self.scores += torch.einsum(
                "npfd,npbd->fb", diff[i : i + step].to(self.score_dtype), g[i : i + step]
            )


def _gradient_hooks(model, points, g, chunk, n, score_dtype, layout):
    """backward hooks that add step summed gradients into g.

    returns (forward hooks, backward hooks). the lean layout needs the
    norm statistics of each layer's ln1 from the same forward pass, so
    it adds forward hooks that keep them.
    """

    def store(bwd_index, grads):
        # fold the step axis back out and sum it away before storing
        g[:, :, bwd_index] += grads.view(chunk, n, *grads.shape[1:]).sum(0)

    def plain(bwd_index):
        def hook(grads, hook):
            store(bwd_index, grads.detach().to(score_dtype))

        return hook

    if layout != "lean":
        return [], [(name, plain(b)) for name, b, _ in points]

    centered = _norm_kind(model)
    stats: dict[int, dict[str, torch.Tensor]] = {}
    fwd_hooks = []
    bwd_hooks = []

    def keep(layer, key):
        def hook(t, hook):
            stats.setdefault(layer, {})[key] = t.detach().to(score_dtype)

        return hook

    def head_input(layer, letter, bwd_index):
        attn = model.blocks[layer].attn

        def hook(grads, hook):
            # [rows, pos, head, d_head] through w gives the gradient at
            # each head's normalized input, then through the folded norm
            weight = getattr(attn, f"W_{letter.upper()}").detach().to(score_dtype)
            upstream = torch.einsum("bphe,hde->bphd", grads.detach().to(score_dtype), weight)
            s = stats[layer]
            x = norm_backward(
                upstream, s["normalized"].unsqueeze(2), s["scale"].unsqueeze(2), centered
            )
            store(bwd_index, x)

        return hook

    for layer in range(model.cfg.n_layers):
        fwd_hooks += [
            (f"blocks.{layer}.ln1.hook_scale", keep(layer, "scale")),
            (f"blocks.{layer}.ln1.hook_normalized", keep(layer, "normalized")),
        ]
        for (_, bwd_index, _), letter in zip(points[layer * 4 : layer * 4 + 3], "qkv", strict=True):
            bwd_hooks.append(
                (f"blocks.{layer}.attn.hook_{letter}", head_input(layer, letter, bwd_index))
            )
        name, bwd_index, _ = points[layer * 4 + 3]
        bwd_hooks.append((name, plain(bwd_index)))
    name, bwd_index, _ = points[-1]
    bwd_hooks.append((name, plain(bwd_index)))
    return fwd_hooks, bwd_hooks


def attribute(
    model,
    graph,
    dataloader,
    metric,
    method: str = "EAP-IG-inputs",
    intervention: str = "patching",
    aggregation: str = "sum",
    ig_steps: int = 5,
    intervention_dataloader=None,
    quiet: bool = True,
    **engine_kwargs,
):
    """drop in for eap.attribute.attribute with method EAP-IG-inputs.

    takes the same arguments and writes graph.scores the same way, so a
    script switches engines by changing one import. each example keeps
    the weight its dataloader batch gives it in the reference, so the
    scores match for any batching. other methods stay with the eap ig
    code. engine_kwargs go to attribute_eap_ig_deferred.
    """
    if method != "EAP-IG-inputs" or intervention != "patching":
        raise NotImplementedError(
            "ragpatch covers EAP-IG-inputs with patching. use eap.attribute.attribute otherwise"
        )
    if aggregation not in ("sum", "mean"):
        raise ValueError(f"aggregation must be sum or mean, got {aggregation}")
    examples, weights = [], []
    for clean, corrupted, labels in dataloader:
        for c, x, lab in zip(clean, corrupted, labels, strict=True):
            examples.append((c, x, lab))
            weights.append(1.0 / len(clean))
    stats = attribute_eap_ig_deferred(
        model, graph, examples, metric, steps=ig_steps, weights=weights, **engine_kwargs
    )
    if aggregation == "mean":
        graph.scores[:] /= model.cfg.d_model
    if not quiet:
        print(f"ragpatch: {stats['n_examples']} examples in {stats['n_passes']} passes")
    return stats
