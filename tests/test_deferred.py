"""the deferred engine against autograd and against the eap ig reference.

the pure pieces run anywhere. the full comparison builds two tiny
random transformers in float64, one shaped like gpt2 (layernormpre)
and one shaped like qwen2.5 (rmsnormpre, grouped query attention,
rotary), and compares every edge score with the reference eap ig loop.
the reference allocates its scores on cuda, so that check needs a gpu.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest
import torch

from ragpatch.deferred import example_weights, norm_backward, plan_passes

EAP_SRC = Path(__file__).resolve().parents[1] / "third_party" / "EAP-IG" / "src"


@pytest.mark.parametrize("centered", [True, False])
def test_norm_backward_matches_autograd(centered):
    torch.manual_seed(0)
    x = torch.randn(3, 5, 4, 16, dtype=torch.float64, requires_grad=True)
    u = torch.randn(3, 5, 4, 16, dtype=torch.float64)
    xc = x - x.mean(-1, keepdim=True) if centered else x
    scale = (xc.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()
    out = xc / scale
    (out * u).sum().backward()
    got = norm_backward(u, out.detach(), scale.detach(), centered)
    torch.testing.assert_close(got, x.grad, rtol=1e-10, atol=1e-12)


def test_norm_backward_broadcasts_over_heads():
    torch.manual_seed(1)
    x = torch.randn(2, 3, 8, dtype=torch.float64)
    xc = x - x.mean(-1, keepdim=True)
    scale = (xc.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()
    u = torch.randn(2, 3, 4, 8, dtype=torch.float64)
    together = norm_backward(u, (xc / scale).unsqueeze(2), scale.unsqueeze(2), True)
    for h in range(4):
        alone = norm_backward(u[:, :, h], xc / scale, scale, True)
        torch.testing.assert_close(together[:, :, h], alone)


def test_head_result_einsum_matches_broadcast_sum():
    torch.manual_seed(2)
    z = torch.randn(2, 5, 3, 4, dtype=torch.float64)
    w = torch.randn(3, 4, 6, dtype=torch.float64)
    broadcast = (z.unsqueeze(-1) * w.view(1, 1, 3, 4, 6)).sum(-2)
    torch.testing.assert_close(torch.einsum("bphd,hdm->bphm", z, w), broadcast)


def test_example_weights_follow_reference_batches():
    assert example_weights(7, 3) == [1 / 3] * 6 + [1.0]
    assert example_weights(4, 5) == [0.25] * 4


def test_plan_passes_covers_rest_once_and_respects_budget():
    rng = random.Random(3)
    for _ in range(200):
        lengths = [rng.randint(3, 40) for _ in range(rng.randint(1, 80))]
        done = rng.sample(range(len(lengths)), k=min(len(lengths), rng.randint(0, 4)))
        per_token = rng.uniform(1.0, 5.0)
        budget = rng.uniform(40, 2000) * per_token
        passes = plan_passes(lengths, done, per_token, budget)
        seen = sorted(i for p in passes for i in p)
        assert seen == sorted(set(range(len(lengths))) - set(done))
        cap = max(int(budget // per_token), max(lengths))
        for p in passes:
            assert len(p) * max(lengths[i] for i in p) <= cap


# whole runs against the reference


class _Tokenizer:
    """whitespace separated integers. enough for pair_token_lengths."""

    padding_side = "right"
    bos_token_id = 0
    pad_token_id = 1

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [[int(t) for t in text.split()] for text in texts]}


def _tokenize_plus(model, inputs, max_length=None):
    ids = [[0] + [int(t) for t in text.split()] for text in inputs]
    n_pos = max(len(i) for i in ids)
    tokens = torch.ones((len(ids), n_pos), dtype=torch.long)
    mask = torch.zeros((len(ids), n_pos), dtype=torch.long)
    for row, seq in enumerate(ids):
        tokens[row, : len(seq)] = torch.tensor(seq)
        mask[row, : len(seq)] = 1
    device = model.cfg.device
    return tokens.to(device), mask.to(device), mask.sum(1).to(device), n_pos


def _metric(logits, clean_logits, input_lengths, labels, mean=True, loss=True):
    rows = torch.arange(logits.shape[0], device=logits.device)
    last = logits[rows, input_lengths - 1]
    labels = torch.tensor(labels, device=logits.device)
    diff = last.gather(-1, labels[:, :1]) - last.gather(-1, labels[:, 1:2])
    out = -diff.squeeze(-1) if loss else diff.squeeze(-1)
    return out.mean() if mean else out


def _tiny_model(kind):
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    common = dict(
        n_layers=2,
        d_model=32,
        n_ctx=32,
        d_head=8,
        n_heads=4,
        d_vocab=40,
        dtype=torch.float64,
        device="cuda",
        seed=0,
    )
    if kind == "gpt2":
        cfg = HookedTransformerConfig(act_fn="gelu_new", normalization_type="LNPre", **common)
    else:
        cfg = HookedTransformerConfig(
            act_fn="silu",
            normalization_type="RMSPre",
            n_key_value_heads=2,
            positional_embedding_type="rotary",
            rotary_dim=8,
            gated_mlp=True,
            **common,
        )
    model = HookedTransformer(cfg)
    model.cfg.use_split_qkv_input = True
    model.cfg.use_attn_result = True
    model.cfg.use_hook_mlp_in = True
    model.cfg.ungroup_grouped_query_attention = True
    model.tokenizer = _Tokenizer()
    return model


def _examples(n, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        length = rng.randint(3, 9)
        clean = " ".join(str(rng.randint(2, 39)) for _ in range(length))
        corrupt = " ".join(str(rng.randint(2, 39)) for _ in range(length))
        out.append((clean, corrupt, [rng.randint(2, 39), rng.randint(2, 39)]))
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the reference allocates on cuda")
@pytest.mark.parametrize("kind", ["gpt2", "qwen"])
@pytest.mark.parametrize(
    "layout,per_pass,max_rows,freeze,trim",
    [
        ("lean", None, None, True, True),
        ("lean", 3, 4, True, True),
        ("lean", 5, None, False, False),
        ("fused", 7, None, True, False),
        ("reference", 2, None, False, True),
    ],
)
def test_deferred_matches_reference(monkeypatch, kind, layout, per_pass, max_rows, freeze, trim):
    if not EAP_SRC.exists():
        pytest.skip("third_party/EAP-IG is not cloned, see docs/env_setup.md")
    sys.path.insert(0, str(EAP_SRC))
    import eap.attribute
    import eap.utils
    from eap.graph import Graph

    from ragpatch.deferred import attribute_eap_ig_deferred

    monkeypatch.setattr(eap.utils, "tokenize_plus", _tokenize_plus)
    monkeypatch.setattr(eap.attribute, "tokenize_plus", _tokenize_plus)

    model = _tiny_model(kind)
    graph = Graph.from_model(model)
    examples = _examples(11, seed=4)
    batch = 4
    loader = [
        (
            [e[0] for e in examples[i : i + batch]],
            [e[1] for e in examples[i : i + batch]],
            [e[2] for e in examples[i : i + batch]],
        )
        for i in range(0, len(examples), batch)
    ]
    reference = eap.attribute.get_scores_eap_ig(model, graph, loader, _metric, steps=5, quiet=True)

    # the graph keeps float32 scores, which would hide float64 agreement
    graph.scores = graph.scores.double()
    attribute_eap_ig_deferred(
        model,
        graph,
        examples,
        _metric,
        steps=5,
        batch_size=batch,
        examples_per_pass=per_pass,
        max_rows=max_rows,
        layout=layout,
        score_dtype=torch.float64,
        freeze_weights=freeze,
        trim_logits=trim,
    )
    torch.testing.assert_close(graph.scores.to(reference.device), reference, rtol=1e-9, atol=1e-11)
    assert model.cfg.use_split_qkv_input and model.cfg.use_attn_result
    assert all(p.requires_grad for p in model.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the reference allocates on cuda")
def test_attribute_is_a_drop_in(monkeypatch):
    """ragpatch.attribute takes eap.attribute.attribute arguments, uneven batches included."""
    if not EAP_SRC.exists():
        pytest.skip("third_party/EAP-IG is not cloned, see docs/env_setup.md")
    sys.path.insert(0, str(EAP_SRC))
    import eap.attribute
    import eap.utils
    from eap.graph import Graph

    import ragpatch

    monkeypatch.setattr(eap.utils, "tokenize_plus", _tokenize_plus)
    monkeypatch.setattr(eap.attribute, "tokenize_plus", _tokenize_plus)
    model = _tiny_model("qwen")
    graph = Graph.from_model(model)
    examples = _examples(10, seed=5)
    cuts = [0, 1, 5, 7, 10]
    loader = [
        tuple([e[k] for e in examples[a:b]] for k in range(3))
        for a, b in zip(cuts, cuts[1:], strict=False)
    ]
    eap.attribute.attribute(model, graph, loader, _metric, "EAP-IG-inputs", ig_steps=5, quiet=True)
    reference = graph.scores.clone().double()
    graph.scores = graph.scores.double()
    ragpatch.attribute(
        model, graph, loader, _metric, "EAP-IG-inputs", ig_steps=5, score_dtype=torch.float64
    )
    torch.testing.assert_close(graph.scores, reference, rtol=1e-5, atol=1e-7)
