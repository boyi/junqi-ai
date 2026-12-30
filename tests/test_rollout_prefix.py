from random import Random

import pytest
import torch

from junqi.envs.game import deal, rotate
from junqi.search.tree import Simulation
from scripts.rollout_fidelity import eligible, predict
from scripts.rollout_prefix import batch, decisions, prefix


def item():
    initial = deal(Random(86324), "train")
    view = Simulation(initial, ()).decision()
    pair = []
    for action in view.actions[:2]:
        sim = Simulation(initial, ())
        sim.move(action)
        while not sim.game.is_terminal():
            sim.move(sim.decision().actions[0])
        pair.append(
            {"events": list(sim.prefix), "score": (1 + sim.game.get_rewards()[0]) / 2}
        )
    return ["mock", 0, 1, 0], view, initial, pair


def test_excludes_first_intervention_and_rotates_each_label():
    sample = item()
    targets = list(decisions(sample))
    assert len(targets) == sum(len(p["events"]) - 1 for p in sample[3])
    for (_, b, n), v, k in targets:
        event = sample[3][b]["events"][n]
        assert n > 0 and event[0] == n % 2
        assert v.actions[k] == rotate(event[1:3], event[0])
        assert all(r >= 0 or r in (-13, -12) for r in v.board)
        if n < 4:
            assert v == prefix(sample, b, n - 1).decision()


def test_alternative_opposing_formation_cannot_change_masks_or_input():
    _, view, army, _ = item()
    other = deal(Random(86325), "train")[:30] + army[30:]
    assert other != army
    alternate = Simulation(other, ()).decision()
    assert alternate == view
    data, legal = batch([view, alternate])
    for values in (*data, legal):
        assert torch.equal(values[0], values[1])


def test_legal_mask_keeps_padding_out_and_informed_mask_is_subset():
    sample = item()
    views = [v for _, v, _ in decisions(sample)]
    data, legal = batch(views)
    assert (~legal).any()
    assert not (data.mask & ~legal).any()
    assert eligible(legal, torch.tensor([len(v.actions) - 1 for v in views])).all()
    assert legal.sum(1).tolist() == [len(v.actions) for v in views]


def test_finished_prefix_is_not_counted_as_a_live_prediction():
    sample = item()
    depth = max(len(z["events"]) for z in sample[3])
    (row,) = predict([sample], None, depth)
    assert not row["live"]
    assert row["scores"] == [z["score"] for z in sample[3]]


def test_teacher_must_match_observed_combat():
    sample = item()
    events = sample[3][0]["events"]
    events[0] = (*events[0][:3], 9, *events[0][4:])
    with pytest.raises(ValueError, match="unreproducible"):
        list(decisions(sample))
