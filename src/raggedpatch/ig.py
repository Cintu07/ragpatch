"""fold ig steps into the batch axis.

the reference eap ig code loops over steps in python. each step runs
one forward pass and one backward pass at a small batch size, so the
gpu spends a lot of time waiting on launches. the same work fits in
one bigger batch. copy each example once per step, interpolate at the
step alpha, run a single forward pass and backward pass over all the
copies, then average the step blocks. the math stays the same, only
the scheduling changes.

memory goes up with the fold, since activations scale with the row
count. plan_step_chunks splits the steps into chunks that fit a row
budget, so a small gpu falls back toward the loop instead of running
out of memory.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch


def ig_alphas(steps: int) -> torch.Tensor:
    """alphas for a run of ig steps, matching the reference loop.

    the reference uses k divided by steps for k from 0 while k stays
    below steps. alpha never reaches 1.0 that way and we keep it that
    way so folded scores compare cleanly with reference scores.
    """
    if steps <= 0:
        raise ValueError("steps must be positive")
    return torch.tensor([k / steps for k in range(steps)], dtype=torch.float32)


def fold_ig_steps(corrupted: torch.Tensor, clean: torch.Tensor, steps: int) -> torch.Tensor:
    """copy a batch into one interpolated row per step and example.

    corrupted holds the alpha 0 end and clean holds the alpha 1 end.
    both have shape [b, ...]. the result has shape [steps * b, ...]
    in step major order, so rows from k times b to k plus 1 times b
    belong to step k.
    """
    if corrupted.shape != clean.shape:
        raise ValueError(
            "corrupted and clean must have identical shapes, got "
            f"{tuple(corrupted.shape)} vs {tuple(clean.shape)}"
        )
    if corrupted.ndim == 0:
        raise ValueError("inputs must have a batch dimension")
    alphas = ig_alphas(steps).to(device=corrupted.device, dtype=corrupted.dtype)
    diff = clean - corrupted
    # shape [steps, b, ...] flattened over the first two dims
    view_shape = (steps, 1) + (1,) * (corrupted.ndim - 1)
    folded = corrupted.unsqueeze(0) + alphas.view(view_shape) * diff.unsqueeze(0)
    return folded.reshape(steps * corrupted.shape[0], *corrupted.shape[1:])


def per_row_alphas(batch_size: int, steps: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """the alpha for every row of a folded batch, in step major order.

    a hook that interpolates inside a model can read its row position
    off this tensor. that replaces the scalar the reference loop closes
    over.
    """
    alphas = ig_alphas(steps)
    return alphas.repeat_interleave(batch_size).to(device=device, dtype=dtype)


def mean_over_steps(folded: torch.Tensor, steps: int, batch_size: int) -> torch.Tensor:
    """average a [steps * b, ...] tensor back down to [b, ...].

    this is the division the reference does once at the end of its
    loop.
    """
    if folded.shape[0] != steps * batch_size:
        raise ValueError(f"expected {steps * batch_size} rows, got {folded.shape[0]}")
    return folded.reshape(steps, batch_size, *folded.shape[1:]).mean(dim=0)


def plan_step_chunks(steps: int, batch_size: int, max_rows: int) -> Iterator[tuple[int, int]]:
    """split steps into chunks that each fit inside max_rows rows.

    yields step ranges written as (start, end) with end excluded. a
    chunk never splits one step across two chunks, which keeps the
    averaging simple. a max_rows at or above steps times batch_size
    gives one chunk and the full fold. a max_rows equal to batch_size
    gives one step per chunk and matches the reference loop.
    """
    if steps <= 0 or batch_size <= 0 or max_rows <= 0:
        raise ValueError("steps, batch_size and max_rows must be positive")
    steps_per_chunk = max(1, max_rows // batch_size)
    start = 0
    while start < steps:
        end = min(start + steps_per_chunk, steps)
        yield start, end
        start = end
