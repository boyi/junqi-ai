"""Contact probes must depend only on the masked pre-move history."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.contact_risk import ContactRisk, features
from junqi.models.policy import load_actor
from junqi.search.tree import Simulation
from scripts.fit_contact_risk import predictions
from scripts.window_audit import worlds

BASE = Path(__file__).parents[1] / "experiments" / "061.pt"


def approach(cell):
    r = json.loads(Path(__file__).with_name("rail_camp.json").read_text())
    events = r["events"] + [[0, 54, 53, 0, -1, -1], [1, 46, cell, 0, -1, -1]]
    return reconstruct(r["own"], 0, events[0][0], events)


def test_reject_private_information_and_wrong_action():
    v = approach(51)
    board = list(v.board)
    board[51] = -10
    with pytest.raises(ValueError, match="unmasked"):
        features(None, replace(v, board=tuple(board)), (53, 51))
    with pytest.raises(ValueError, match="officer"):
        features(None, v, (48, 52))


@pytest.mark.skipif(not BASE.exists(), reason="requires 061")
def test_distinct_formations_and_both_seats_have_same_features():
    torch.set_num_threads(1)
    v = approach(51)
    actor = load_actor(BASE)
    x, t = features(actor, v, (53, 51))
    assert len(x) == 44 and len(t) == 6 and len(t[-1]) == 29
    assert t[-1][0] == 1 and t[-1][2:4] == [9 / 11, 10 / 11]
    assert 0 <= x[1] < 1e-4
    events = [
        [
            1 - p,
            *rotate((i, j), 1),
            k,
            59 - y if y >= 0 else -1,
            59 - z if z >= 0 else -1,
        ]
        for p, i, j, k, _, z, y in v.history
    ]
    seen = set()
    for _, b in worlds(v, 970001):
        seen.add(tuple(b))
        own = private_setup([-a for a in b[::-1]], 1)
        u = reconstruct(own, 1, events[0][0], events)
        assert u == Simulation(b, v.history).decision() == v
        assert features(actor, u, (53, 51)) == (x, t)
    assert len(seen) == 2


def test_static_ignores_path_and_ensemble_restores():
    x = torch.zeros(2, 44)
    x[:, 1] = 0.7
    path = torch.zeros(2, 6, 29)
    path[1, -1] = 1.0
    payload = {"calibration": torch.tensor([1.0, 0.0])}
    for key in ("static", "track"):
        net = ContactRisk(44, 29, temporal=key == "track")
        payload[key] = [net.state_dict()]
    scores = predictions(payload, x, path)
    torch.testing.assert_close(scores["scale"], scores["061"])
    torch.testing.assert_close(scores["static"][0], scores["static"][1])
    torch.testing.assert_close(scores["track"], net(x, path).sigmoid())
    payload["track"] = []
    with pytest.raises(ValueError, match="empty"):
        predictions(payload, x, path)
