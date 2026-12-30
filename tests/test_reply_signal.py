"""The opponent may choose to approach a superior officer with a bomb."""

import json
from pathlib import Path

import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.rescue import Defence
from scripts.reply_signal import forecast, signal

BASE = Path(__file__).parents[1] / "experiments" / "061.pt"


def after(j):
    r = json.loads(Path(__file__).with_name("rail_camp.json").read_text())
    events = r["events"] + [[0, 54, 53, 0, -1, -1], [1, 46, j, 0, -1, -1]]
    return reconstruct(r["own"], 0, events[0][0], events)


def test_two_different_defensive_obligations():
    k2, k3 = after(51), after(52)
    # At K2, a platoon can screen the senior piece. At K3, vacating K4
    # or withholding the commander has no corresponding two-turn proof.
    assert Defence(k2).check(k2.actions, 3, True) == set(k2.actions)
    assert (48, 52) in k2.actions
    assert Defence(k3).check(k3.actions, 2, True) == {(53, 52)}


def test_require_repeated_exclusive_agreement():
    assert not signal([(3, 0), (10, 1)])
    assert not signal([(3, 1), (10, 3)])
    assert signal([(3, 0), (10, 2)])


@pytest.mark.skipif(not BASE.exists(), reason="requires 061")
def test_matched_opponent_uses_only_its_pre_move_observation():
    torch.set_num_threads(1)
    actor = load_actor(BASE)
    k2 = forecast(actor, after(51))
    k3 = forecast(actor, after(52))
    assert [r for r, _ in k2] == [2, 3, 4, 5, 6, 7, 10]
    assert signal(k2) and not signal(k3)
