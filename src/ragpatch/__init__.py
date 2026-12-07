"""fast eap ig attribution for the mib benchmark.

deferred.py holds the current engine. it computes the same edge scores
as the eap ig reference with deferred scoring, a lean transformerlens
layout and passes sized from free memory, and attribute() takes the
same arguments as eap.attribute.attribute. mib_engine.py holds the
earlier folded engine and the relevance patching variant, with the
detach tricks for that in relp.py. parity tests pin the scores down
before any timing is trusted.
"""

from .batching import (
    BatchStats,
    batch_stats,
    length_grouped_batches,
    sequential_batches,
)
from .deferred import attribute, attribute_eap_ig_deferred
from .ig import fold_ig_steps, mean_over_steps, per_row_alphas, plan_step_chunks
from .mib_engine import attribute_eap_ig_folded, attribute_relp
from .scoring import scores_step_folded, scores_step_loop

__all__ = [
    "BatchStats",
    "attribute",
    "attribute_eap_ig_deferred",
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

__version__ = "0.3.0"
