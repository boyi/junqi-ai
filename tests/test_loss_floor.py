import json
from pathlib import Path
from random import Random
from unittest.mock import patch

import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.loss_floor import reconsider, sacrifice
from junqi.search.tree import Search
from scripts.afterstate_pairs import load
from scripts.safe_replay import invariant
from scripts.teach_probe import best


def view():
    row = json.loads(Path(__file__).with_name("loss_floor_case.json").read_text())
    assert set(row) == {"own", "first", "events"}
    return reconstruct([0] * 30 + row["own"], 0, row["first"], row["events"])


@pytest.mark.parametrize(
    ("chance", "value", "override"),
    [(0.5, 0.59, False), (0.95, 0.60, True), (0.49, 0.59, True), (0.0, None, True)],
)
def test_floor_only_vetoes_likely_losing_contacts(chance, value, override):
    v = view()
    old = (25, 10)
    new = (5, 0)
    weights = [float(m == old) for m in v.actions]
    with (
        patch("junqi.search.loss_floor.decide", return_value=new),
        patch("junqi.search.loss_floor.sacrifice", return_value=(chance, value)),
    ):
        result = reconsider(None, v, weights, weights)
        assert best(v, result) == (new if override else old)


def test_two_mine_risks_are_computed_before_play(tmp_path):
    root = Path(__file__).parents[1] / "experiments"
    if not (root / "078G.pt").exists():
        pytest.skip("requires 078G")
    torch.set_num_threads(1)
    with pytest.raises(ValueError, match="secure draws"):
        Search(dict(load(root / "078.pt"), loss_floor078=True))
    model = tmp_path / "strict.pt"
    torch.save(dict(load(root / "078G.pt"), loss_floor078=True), model)
    v = view()
    assert v.quiet == 68 and v.board[5] == 9
    a = load_actor(model)
    for m in [(5, 0), (5, 6)]:
        p, value = sacrifice(a.search, v, m)
        assert p > 0.95 and 0.58 < value < 0.60
    assert best(v, invariant(load_actor(root / "078G.pt"), v, Random(782))) == (5, 0)
    assert best(v, invariant(a, v, Random(782))) == (25, 10)
