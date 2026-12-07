"""folded scoring matches the step loop the reference uses, on fixed and random
shapes."""

import random

import torch

from ragpatch.scoring import scores_step_folded, scores_step_loop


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
