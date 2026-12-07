"""randomised property tests for the engine core.

the fixed tests in test_ragged.py cover the shapes somebody thought of
ahead of time. these run many random shapes and check the invariants
that have to hold for every input. batching covers each example once
and respects its token budget. folding and averaging round trip.
folded scores match loop scores in float64 across shapes. chunk plans
cover every step with no gaps and no overlaps.

seeds are fixed so a failure reproduces on any machine.
"""

import random

import torch

from ragpatch.batching import batch_stats, length_grouped_batches
from ragpatch.ig import fold_ig_steps, mean_over_steps, plan_step_chunks
from ragpatch.scoring import scores_step_folded, scores_step_loop


def test_batching_coverage_and_budget_random():
    for seed in range(25):
        rng = random.Random(seed)
        n = rng.randint(1, 120)
        lengths = [rng.randint(1, 300) for _ in range(n)]
        max_tokens = max(lengths) * rng.randint(1, 8)
        batches = length_grouped_batches(
            lengths, max_batch_size=rng.randint(1, 20), max_tokens=max_tokens
        )
        flat = [i for b in batches for i in b]
        assert sorted(flat) == list(range(n)), f"coverage broke at seed {seed}"
        for b in batches:
            if len(b) > 1:
                padded = len(b) * max(lengths[i] for i in b)
                assert padded <= max_tokens, f"budget broke at seed {seed}"
        stats = batch_stats(lengths, batches)
        assert stats.ragged_tokens == sum(lengths)
        assert stats.padded_tokens >= stats.ragged_tokens


def test_fold_and_average_roundtrip_random():
    for seed in range(25):
        rng = random.Random(1000 + seed)
        gen = torch.Generator().manual_seed(5000 + seed)
        b = rng.randint(1, 9)
        width = rng.randint(1, 12)
        steps = rng.randint(1, 12)
        corrupted = torch.randn(b, width, generator=gen)
        clean = torch.randn(b, width, generator=gen)
        folded = fold_ig_steps(corrupted, clean, steps)
        assert folded.shape == (steps * b, width)
        # averaging the folded rows step block by step block must give
        # the mean of the manual interpolations
        manual = torch.stack(
            [corrupted + (k / steps) * (clean - corrupted) for k in range(steps)]
        ).mean(0)
        assert torch.allclose(mean_over_steps(folded, steps, b), manual, atol=1e-6)


def test_scoring_parity_random_float64():
    for seed in range(25):
        rng = random.Random(2000 + seed)
        gen = torch.Generator().manual_seed(7000 + seed)
        b = rng.randint(1, 8)
        p = rng.randint(1, 20)
        d = rng.randint(1, 24)
        s = rng.randint(1, 10)
        act_diff = torch.randn(b, p, d, generator=gen, dtype=torch.float64)
        grads = torch.randn(s, b, p, d, generator=gen, dtype=torch.float64)
        loop = scores_step_loop(act_diff, grads)
        folded = scores_step_folded(act_diff, grads.reshape(s * b, p, d))
        assert torch.allclose(loop, folded, atol=1e-9), f"parity broke at seed {seed}"


def test_chunk_plan_random():
    for seed in range(25):
        rng = random.Random(3000 + seed)
        steps = rng.randint(1, 40)
        b = rng.randint(1, 16)
        max_rows = rng.randint(1, 200)
        chunks = list(plan_step_chunks(steps, b, max_rows))
        covered = [s for a, end in chunks for s in range(a, end)]
        assert covered == list(range(steps)), f"coverage broke at seed {seed}"
        for a, end in chunks:
            assert a < end
            if end - a > 1:
                assert (end - a) * b <= max_rows or b > max_rows


def test_auto_max_rows_matches_measured_cells():
    # caps fitted against the three cells in docs/results.md on an
    # 8 gb class card with batch size five
    from types import SimpleNamespace

    from ragpatch.mib_engine import _auto_max_rows

    total = 8546484224

    def fake(n_layers, d_model):
        return SimpleNamespace(cfg=SimpleNamespace(n_layers=n_layers, d_model=d_model))

    # gpt2 on ioi. short prompts. the rule rounds past twenty five,
    # which still folds all five steps in one chunk at batch five.
    assert _auto_max_rows(fake(12, 768), 18, 5, total) == 30
    # qwen2.5 on ioi. twice the layers. caps ten and fifteen both fit
    # in the measured runs. the auto rule rounds to fifteen.
    assert _auto_max_rows(fake(24, 896), 17, 5, total) == 15
    # gpt2 on mcqa. long prompts. the real global max length lands
    # the rule at ten. a shorter max length here rounds to fifteen.
    assert _auto_max_rows(fake(12, 768), 45, 5, total) == 15
    assert _auto_max_rows(fake(12, 768), 48, 5, total) == 10
    # the cap never drops below one step at the current batch size
    assert _auto_max_rows(fake(24, 896), 500, 5, total) == 5
