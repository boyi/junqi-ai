import json

import pytest
import torch

from junqi.models.bomb_value import COLUMNS, Panel, casualties, expectation, predict
from scripts.fit_bomb_value import data, fit


def pair():
    n = len(COLUMNS)
    return Panel((6, 9), (0.75, 0.25), ((0.0,) * n, (0.0,) * (n - 1) + (1.0,)))


def test_value_averages_over_support_and_preserves_rank_order():
    p = pair()
    flipped = Panel(*(x[::-1] for x in p))
    weights = torch.zeros(2, len(COLUMNS) + 1, dtype=torch.float64)
    weights[:, -1] = 1
    s = predict(weights, p)
    assert s == predict(weights, flipped)
    assert s.gap == 0.25 and s.spread == 0.0
    assert s.early == 0 and s.late == 0.25


@pytest.mark.parametrize(
    "p",
    [
        pair()._replace(probabilities=(0.2, 0.3)),
        pair()._replace(probabilities=(0.0, 1.0)),
        pair()._replace(ranks=(9, 9)),
        pair()._replace(ranks=(6, 11)),
        pair()._replace(rows=((1.0,), (0.0,))),
    ],
)
def test_bad_support_cannot_produce_a_score(p):
    with pytest.raises(ValueError):
        expectation(p)


def test_book_training_label_changes_only_the_conditional_row(tmp_path):
    p = pair()
    path = tmp_path / "pairs.jsonl"
    rows = [
        {"group": i, "old_bomb": False, "panel": p, "scores": [1, 0.5], "rank": k}
        for i, k in enumerate(p.ranks)
    ]
    path.write_text("".join(json.dumps(z) + "\n" for z in rows))
    x, t, y, old = data(path, 0, 2)
    assert torch.equal(x[0], x[1])
    assert not torch.equal(t[0], t[1])
    assert y.tolist() == [0.5, 0.5] and not old.any()
    rows[1]["group"] = 0
    path.write_text("".join(json.dumps(z) + "\n" for z in rows))
    with pytest.raises(ValueError, match="layout"):
        data(path, 0, 2)


def test_fitted_difference_is_seeded_and_holds_averaged_features():
    rng = torch.Generator().manual_seed(991)
    x = torch.randn((48, len(COLUMNS)), generator=rng, dtype=torch.float64)
    y = torch.sign(x[:, 3])
    a = fit(x, y)
    b = fit(x, y)
    assert torch.equal(a, b)
    assert a[:, 4].mean() > 0
    p = pair()
    z = predict(a, p)
    rows = torch.tensor(p.rows, dtype=torch.float64)
    raw = rows @ a[:, 1:].T + a[:, 0]
    assert z.gap == pytest.approx(
        0.75 * float(raw[0].mean()) + 0.25 * float(raw[1].mean())
    )


def test_casualty_counts_exclude_a_won_defence_and_an_empty_step():
    assert casualties(
        [
            (0, 0, 1, 2, 8, -1, -1),
            (1, 1, 2, 2, 9, -1, -1),
            (0, 2, 3, 0, 7, -1, -1),
            (1, 3, 4, 1, 1, -1, -1),
            (0, 5, 6, 3, 10, -1, -1),
            (1, 7, 8, 4, 12, -1, -1),
        ]
    ) == (4, 1, 1)
