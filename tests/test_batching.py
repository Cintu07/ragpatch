"""length grouping covers every example once, respects its token budget and pads
less than sequential batches."""

import random

from ragpatch.batching import batch_stats, length_grouped_batches, sequential_batches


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
