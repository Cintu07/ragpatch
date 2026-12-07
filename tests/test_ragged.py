"""tests for batching, ig folding, and score parity.

these tests are the contract for the repo. the folded path has to match
the loop path to float tolerance, and the batching code has to cover
every example exactly once. they run on cpu in seconds with no model
downloads.
"""

import torch

from raggedpatch.batching import batch_stats, length_grouped_batches, sequential_batches
from raggedpatch.ig import (
    fold_ig_steps,
    ig_alphas,
    mean_over_steps,
    per_row_alphas,
    plan_step_chunks,
)
from raggedpatch.scoring import scores_step_folded, scores_step_loop


def test_batches_cover_every_example_once():
    lengths = [3, 17, 5, 9, 1, 128, 7, 7, 42, 2] * 5
    batches = length_grouped_batches(lengths, max_batch_size=8)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(len(lengths)))


def test_length_grouping_reduces_padding_vs_sequential():
    # alternating short and long lengths is the bad case for sequential
    # batches. grouping should waste far fewer padded tokens.
    lengths = [4, 200] * 20
    grouped = length_grouped_batches(lengths, max_batch_size=10)
    sequential = sequential_batches(len(lengths), 10)
    g = batch_stats(lengths, grouped)
    s = batch_stats(lengths, sequential)
    assert g.padded_tokens < s.padded_tokens
    assert g.padding_waste_fraction < s.padding_waste_fraction


def test_token_budget_respected():
    lengths = [10, 50, 30, 90, 12, 12, 12, 200]
    max_tokens = 200
    batches = length_grouped_batches(lengths, max_batch_size=64, max_tokens=max_tokens)
    for b in batches:
        if len(b) > 1:
            assert len(b) * max(lengths[i] for i in b) <= max_tokens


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


def test_folded_scores_match_step_loop():
    torch.manual_seed(1)
    B, P, D, S = 6, 11, 8, 5
    act_diff = torch.randn(B, P, D, dtype=torch.float64)
    grads = torch.randn(S, B, P, D, dtype=torch.float64)
    grads_folded = grads.reshape(S * B, P, D)

    loop = scores_step_loop(act_diff, grads)
    folded = scores_step_folded(act_diff, grads_folded)
    assert loop.shape == folded.shape == (B, D)
    assert torch.allclose(loop, folded, atol=1e-10)


def test_folded_scores_match_step_loop_float32():
    torch.manual_seed(2)
    B, P, D, S = 4, 7, 16, 10
    act_diff = torch.randn(B, P, D)
    grads_folded = torch.randn(S * B, P, D)
    loop = scores_step_loop(act_diff, grads_folded.reshape(S, B, P, D))
    folded = scores_step_folded(act_diff, grads_folded)
    assert torch.allclose(loop, folded, atol=1e-5)
