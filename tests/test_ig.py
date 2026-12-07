"""folding ig steps into rows reproduces the reference interpolation, and chunk
plans cover every step once."""

import random

import torch

from ragpatch.ig import (
    fold_ig_steps,
    ig_alphas,
    mean_over_steps,
    per_row_alphas,
    plan_step_chunks,
)


def test_ig_alphas_match_reference_loop():
    # the reference uses k divided by steps for k below steps
    expected = torch.tensor([0.0, 0.2, 0.4, 0.6, 0.8])
    assert torch.allclose(ig_alphas(5), expected)


def test_fold_matches_manual_interpolation():
    torch.manual_seed(0)
    corrupted = torch.randn(3, 4)
    clean = torch.randn(3, 4)
    steps = 5
    folded = fold_ig_steps(corrupted, clean, steps)
    assert folded.shape == (steps * 3, 4)
    for k in range(steps):
        expected = corrupted + (k / steps) * (clean - corrupted)
        assert torch.allclose(folded[k * 3 : (k + 1) * 3], expected)


def test_per_row_alphas():
    alphas = per_row_alphas(batch_size=3, steps=4)
    assert alphas.tolist() == [0.0] * 3 + [0.25] * 3 + [0.5] * 3 + [0.75] * 3


def test_mean_over_steps_inverts_folding():
    x = torch.randn(4 * 3, 7)
    reduced = mean_over_steps(x, steps=4, batch_size=3)
    manual = torch.stack([x[k * 3 : (k + 1) * 3] for k in range(4)]).mean(0)
    assert torch.allclose(reduced, manual)


def test_plan_step_chunks_covers_all_steps():
    for max_rows in (3, 6, 7, 12, 1000):
        chunks = list(plan_step_chunks(steps=5, batch_size=3, max_rows=max_rows))
        covered = [s for a, b in chunks for s in range(a, b)]
        assert covered == list(range(5))
        for a, b in chunks[:-1]:
            assert (b - a) * 3 <= max_rows or max_rows < 3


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
