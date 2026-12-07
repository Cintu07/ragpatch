"""relevance propagation rules as forward hooks.

relp replaces the plain gradients in attribution patching with lrp
propagation coefficients. for linear layers the zero rule gives the
same coefficient as the ordinary gradient, so nothing changes there.
the nonlinear pieces are where relevance patching differs from
attribution patching, and each one has a standard rule that can be
expressed as a detach trick in the forward pass.

layernorm rule. the scale term (eps plus var) gets treated as a
constant. transformerlens exposes that scale at hook_scale on every
norm module, including the folded pre norm modules gpt2 uses here.

attention rule. detaching the pattern exists behind a flag and stays
off by default. our ablation on gpt2 ioi showed pattern detach
destroying the mlp correlation, which went from 0.974 without it to
negative with it, so the shipped variant keeps qk gradients intact.

activation rule. gelu and silu get treated through the identity rule.
the output writes as x times phi of x with phi held constant, so the
backward pass sees phi as the local gain instead of the full gelu
derivative.

the forward values stay the same under all three tricks. only the
backward pass changes, which is exactly where the propagation
coefficient comes from.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch


def _detach_hook(acts, hook):
    return acts.detach()


def _identity_wrapped(fn):
    def wrapped(x):
        safe_x = torch.where(x.abs() > 1e-6, x, torch.ones_like(x))
        phi = fn(x) / safe_x
        phi = torch.where(x.abs() > 1e-6, phi, torch.full_like(x, 0.5))
        return x * phi.detach()

    return wrapped


@contextmanager
def relp_hooks(model, detach_pattern: bool = False, detach_gelu: bool = True) -> Iterator[None]:
    """apply the lrp detach tricks for one backward pass.

    scales and attention patterns detach through forward hooks. mlp
    activations swap to the identity rule form for the duration of
    the context. original activations get restored on exit. the two
    flags exist for ablation runs that turn one trick off at a time.
    """
    fwd_hooks = [
        (name, _detach_hook)
        for name in model.hook_dict
        if name.endswith("hook_scale") or (detach_pattern and name.endswith("hook_pattern"))
    ]
    saved = []
    if detach_gelu:
        for block in model.blocks:
            mlp = block.mlp
            if getattr(mlp, "act_fn", None) is not None:
                saved.append((mlp, mlp.act_fn))
                mlp.act_fn = _identity_wrapped(mlp.act_fn)
    try:
        with model.hooks(fwd_hooks=fwd_hooks):
            yield
    finally:
        for mlp, original in saved:
            mlp.act_fn = original
