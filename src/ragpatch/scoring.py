"""loop scoring and folded scoring on plain tensors.

an eap edge score is clean act minus corrupt act, times the gradient,
summed over positions and averaged over examples and ig steps. the
reference code builds that score inside backward hooks, one ig step
at a time.

this file does the same sum two ways so the equivalence can be tested
without a model. scores_step_loop walks the steps like the reference.
scores_step_folded takes gradients already folded into the batch axis
and averages the step blocks back together.

both must agree to float tolerance. the tests check that, and the
baseline script checks it again on real hooks before any timing gets
reported. a speedup with no parity check next to it is worth nothing.
"""

from __future__ import annotations

import torch

from .ig import mean_over_steps


def scores_step_loop(act_diff: torch.Tensor, grads: torch.Tensor) -> torch.Tensor:
    """scores built one ig step at a time, like the reference.

    act_diff has shape [b, p, d] and holds clean act minus corrupt act.
    grads has shape [s, b, p, d] with one slab per ig step. the result
    has shape [b, d], summed over positions, averaged over steps.
    """
    if grads.ndim != 4:
        raise ValueError(f"grads must be [s, b, p, d], got shape {tuple(grads.shape)}")
    steps = grads.shape[0]
    total = torch.zeros_like(act_diff[:, 0, :])
    for s in range(steps):
        total = total + (act_diff * grads[s]).sum(dim=1)
    return total / steps


def scores_step_folded(act_diff: torch.Tensor, grads_folded: torch.Tensor) -> torch.Tensor:
    """the same scores from gradients folded into the batch axis.

    grads_folded has shape [s * b, p, d] in step major order. the
    result has shape [b, d] and must match scores_step_loop.
    """
    steps_times_batch, _, _ = grads_folded.shape
    batch_size = act_diff.shape[0]
    if steps_times_batch % batch_size != 0:
        raise ValueError("folded grads rows must be a multiple of the batch size")
    steps = steps_times_batch // batch_size
    # repeat the act diff once per step block, then average the blocks
    diffs = act_diff.repeat(steps, 1, 1)
    per_row = (diffs * grads_folded).sum(dim=1)  # [s * b, d]
    return mean_over_steps(per_row, steps, batch_size)
