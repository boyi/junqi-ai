from copy import deepcopy
from random import Random

import pytest
import torch

from junqi.models.informed import PRIOR
from scripts.evolve import Layout, boards
from scripts.strategy import accept, archive_step, behavior, explore, temperature


def test_cooling_and_acceptance():
    assert [temperature(i) for i in range(1, 6)] == [0.08, 0.04, 0.02, 0.01, 0.01]
    assert accept(0, 0.01, Random(1))
    assert accept(-0.05, temperature(1), Random(1))
    assert not accept(-0.05, temperature(4), Random(1))


def test_explore_preserves_lineage():
    original = dict(actor=dict(prior=torch.tensor(list(PRIOR.values())), other=torch.ones(2)))
    donor = deepcopy(original)
    donor["actor"]["prior"] += 1
    a = explore(deepcopy(original), donor, 19)
    b = explore(deepcopy(original), donor, 19)
    assert torch.equal(a["actor"]["prior"], b["actor"]["prior"])
    assert torch.equal(a["actor"]["other"], original["actor"]["other"])
    assert torch.equal(donor["actor"]["prior"], original["actor"]["prior"] + 1)
    changed = a["actor"]["prior"] != original["actor"]["prior"]
    assert changed.sum() == 7
    assert not changed[list(PRIOR).index("flag")]


def test_behavior_sides_and_empty():
    h = Layout().sample(2, "train")[1]
    for t in boards(h, h, ("current", "base")):
        assert behavior([t.record()]) == [0, 0, 0, 3]
    with pytest.raises(ValueError):
        behavior([])


def test_archive_freezes_thresholds(monkeypatch, tmp_path):
    rows = [
        dict(arm=arm, path=f"{arm}{i}.pt", score=i / 10) for arm in ("evo", "rl") for i in (0, 1)
    ]
    monkeypatch.setattr("scripts.strategy.records", lambda path: path.stem)
    monkeypatch.setattr("scripts.strategy.behavior", lambda stem: [int(stem[-1])] * 4)
    archive = {}
    result = archive_step(tmp_path, rows, archive, None, 101, 1)
    assert result["cuts"] == [0.5] * 4
    assert result["accepted"] == ["evo0.pt", "evo1.pt"]
    assert len(archive) == 2
    next_result = archive_step(tmp_path, rows[:2], archive, result["cuts"], 101, 2)
    assert result["cells"]["evo0.pt"] == next_result["cells"]["evo0.pt"]


@pytest.mark.parametrize("side", [0, 1])
def test_first_contact_is_symmetric(side):
    from junqi.envs.game import arrange

    half = Layout().sample(1, "train")[1][0]
    arrange(half, "flank", Random(2))
    table = boards([half], [half], ("current", "base"))[0]
    table.first = side
    if side:
        table.players = table.players[::-1]
    # Equal platoon leaders meet across the left bridge.
    table.events = [[side, 25 if side else 30, 30 if side else 25, 3, -1, -1]]
    assert behavior([table.record()]) == [1, 1, 0, 3]


def test_prior_swap_measures_only_scalar_effect_and_restores():
    from scripts.evolve_diversity import prior_swap

    class Actor:
        def __init__(self, k):
            self.prior = torch.tensor([[k, -k]])

        def __call__(self, views):
            return self.prior

    models = {"rl": [Actor(1), Actor(1)], "evo": [Actor(1), Actor(-1)]}
    assert prior_swap(models, None) == {"rl": 1, "evo": 0}
    assert models["evo"][1].prior.tolist() == [[-1, 1]]


def test_prior_source_is_same_lineage_not_match_opponent():
    from scripts.strategy_swap import counterpart

    assert counterpart("evo/g04-07.pt") == "rl/g04-07.pt"
    assert counterpart("rl/g04-13.pt") == "evo/g04-13.pt"
