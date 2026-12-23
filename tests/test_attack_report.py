"""Guard the paired evidence behind the attack report."""

from pathlib import Path
from types import SimpleNamespace
import json

import pytest
import torch

from junqi.search.tree import Simulation
from scripts.attack_memory import initial_positions
from scripts.confirm_candidate import prefix
from scripts.report_attack import archive, direct
from scripts.shuttle_pooled import setups


def test_reject_mixed_probes_and_wrong_outcome():
    key = dict(folder="duel", game=2, ply=3, moves=[[7, 8], [9, 13]])
    row = dict(key, delta=0.5, left=3, depth=2, won=True)
    teacher = dict(short=True, score=1)
    audit = dict(key, observed=[0.5, 1], continued=[[0.5, 1], [0.5, 1]], realised=True,
                 estimated=[[0, False], [60, True]], actual=[False, True],
                 teachers=[[teacher] * 3] * 2)
    result = direct([row], [audit])
    assert result["consistent"] == {"up": 1} and result["tactical"]["proof"] == 1
    assert result["independent"] == [0, 60 / 64]
    for change in (dict(game=1), dict(observed=[0, 1]), dict(realised=False),
                   dict(continued=[[1, 1], [1, 1]])):
        with pytest.raises(ValueError):
            direct([row], [dict(audit, **change)])
    with pytest.raises(ValueError):
        direct([row, row], [audit, audit])
    with pytest.raises(ValueError):
        direct([row], [])


def test_historical_delta_requires_matching_inputs():
    row = dict(folder="duel", game=2, counts={"proof": 2}, score=0.5)
    changed = dict(row, change={}, result={"score": 1})
    assert archive([row], [changed])["changes"] == [{}, {"up": 1}]
    with pytest.raises(ValueError):
        archive([row], [dict(changed, score=0)])
    with pytest.raises(ValueError):
        archive([row], [dict(changed, counts={"proof": 3})])


def test_memory_lab_preserves_live_truth_and_private_view():
    cases = json.loads(Path(__file__).with_name("attack_cases.json").read_text())
    v = prefix(cases["proof"])
    model = SimpleNamespace(search=SimpleNamespace(distribution=lambda e, h: torch.ones(25, 12) / 12))
    original = next(setups(model, v, 16))
    board = Simulation(original, v.history).game.get_global_state()[0]
    samples = list(initial_positions(model, v, board, 5, 12))
    assert len(set(map(tuple, samples))) == 5
    assert samples == list(initial_positions(model, v, board, 5, 12))
    for initial in samples:
        sim = Simulation(initial, v.history)
        assert sim.game.get_global_state()[0] == board
        assert sim.decision() == v
