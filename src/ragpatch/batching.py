"""grouped batching for attribution runs.

the mib reference pads each batch out to the longest example in it.
tokenize_plus in the eap ig utils does this with right side padding.
when a batch mixes short prompts with long ones, most of the padded
positions are wasted compute.

grouping examples of similar length into one batch cuts that waste
while leaving the scores exactly as they were. this file works on
plain lengths on purpose so it can be tested without a gpu or a model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass
class BatchStats:
    """token counts for a set of batches."""

    n_examples: int
    ragged_tokens: int  # sum of true lengths
    padded_tokens: int  # sum over batches of batch size times max length
    n_batches: int

    @property
    def padding_waste_fraction(self) -> float:
        """share of padded tokens that are pure padding."""
        if self.padded_tokens == 0:
            return 0.0
        return 1.0 - self.ragged_tokens / self.padded_tokens

    @property
    def speedup_upper_bound(self) -> float:
        """best case gain from removing padding, by token count alone.

        treat this as an upper bound on token reduction. real wall
        time also depends on kernel behaviour, so never quote it as a
        measured speedup.
        """
        if self.ragged_tokens == 0:
            return 1.0
        return self.padded_tokens / self.ragged_tokens


def length_grouped_batches(
    lengths: Sequence[int],
    max_batch_size: int,
    max_tokens: int | None = None,
) -> list[list[int]]:
    """pack example indices into batches of similar length.

    indices get sorted by length, longest first, then packed in order.
    a batch closes when it hits max_batch_size or when one more example
    would push the padded token count past max_tokens.

    every index shows up exactly once in the result.
    """
    if max_batch_size <= 0:
        raise ValueError("max_batch_size must be positive")
    if max_tokens is not None and max_tokens <= 0:
        raise ValueError("max_tokens must be positive if given")

    order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)

    batches: list[list[int]] = []
    current: list[int] = []
    current_max = 0
    for idx in order:
        length = lengths[idx]
        new_max = max(current_max, length)
        would_exceed = max_tokens is not None and (len(current) + 1) * new_max > max_tokens
        if current and (len(current) >= max_batch_size or would_exceed):
            batches.append(current)
            current = []
            current_max = 0
            new_max = length
        current.append(idx)
        current_max = new_max
    if current:
        batches.append(current)
    return batches


def batch_stats(lengths: Sequence[int], batches: Sequence[Sequence[int]]) -> BatchStats:
    """padded and true token counts for a batching."""
    padded = 0
    for batch in batches:
        if not batch:
            continue
        padded += len(batch) * max(lengths[i] for i in batch)
    return BatchStats(
        n_examples=len(lengths),
        ragged_tokens=int(sum(lengths)),
        padded_tokens=int(padded),
        n_batches=len(batches),
    )


def sequential_batches(n: int, max_batch_size: int) -> list[list[int]]:
    """plain sequential batches. this is the ungrouped reference habit."""
    return [
        list(range(start, min(start + max_batch_size, n))) for start in range(0, n, max_batch_size)
    ]
