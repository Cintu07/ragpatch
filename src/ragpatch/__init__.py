"""fast eap and eap ig attribution for the mib benchmark.

two changes over the reference code, both exact in the math. examples
get grouped by length so padding waste drops. ig steps get folded
into the batch axis so the loop of small passes becomes one big pass.
parity tests pin the scores down before any timing is trusted.
relp.py holds the relevance propagation detach tricks for a single
backward pass variant of the same scoring.
"""

from .batching import (
    BatchStats,
    batch_stats,
    length_grouped_batches,
    sequential_batches,
)
from .ig import fold_ig_steps, mean_over_steps, per_row_alphas, plan_step_chunks
from .mib_engine import attribute_eap_ig_folded, attribute_relp
from .scoring import scores_step_folded, scores_step_loop

__all__ = [
    "BatchStats",
    "attribute_eap_ig_folded",
    "attribute_relp",
    "batch_stats",
    "fold_ig_steps",
    "length_grouped_batches",
    "mean_over_steps",
    "per_row_alphas",
    "plan_step_chunks",
    "scores_step_folded",
    "scores_step_loop",
    "sequential_batches",
]

__version__ = "0.1.0"
