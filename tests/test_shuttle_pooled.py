"""Keep the chosen pair and the sample independent of the recorded opponent."""

from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.envs.game import deal
from junqi.search.tree import Simulation
from scripts import shuttle_pooled


def test_shuttle_resampling_keeps_private_information_out(monkeypatch):
    initial = deal(Random(23), "test")
    sim = Simulation(initial, ())
    for move in [(35, 36), (35, 36), (36, 35), (36, 35)] * 2:
        sim.move(move)
    view = sim.decision()
    sim.move((35, 36))
    record = dict(players=["a", "b"], game=1, first=0, initial=initial, events=sim.prefix)
    model = SimpleNamespace(search=SimpleNamespace(distribution=lambda e, h: torch.ones(25, 12) / 12))
    monkeypatch.setattr(shuttle_pooled, "choose", lambda actor, v: (35, 36))

    def verify(board, v, move, *args):
        assert Simulation(board, v.history).decision() == v == view
        return tuple(board)

    monkeypatch.setattr(shuttle_pooled, "continuation", verify)

    def probe(game, ply=9, other=(30, 36)):
        return list(shuttle_pooled.audit(model, None, game, ply, count=16, alternative=other))

    rows = probe(record)
    changed = deal(Random(24), "test")[:30] + initial[30:]
    assert rows == probe(dict(record, initial=changed))
    assert len({row["lines"][0] for row in rows}) > 1
    assert all(row["lines"][0] == row["lines"][1] for row in rows)
    with pytest.raises(ValueError, match="challenger"):
        probe(record, ply=8)
    with pytest.raises(ValueError, match="shuttle"):
        probe(record, ply=1)
    with pytest.raises(ValueError, match="different allowed"):
        probe(record, other=(35, 36))
