"""the automatic row cap lands on the caps measured to fit an 8 gb card."""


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
