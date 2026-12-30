"""Regression inputs contain only the private half and the public prefix."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.tree import Simulation
from junqi.training.branches import finish
from scripts.check_draws import choose
from scripts.hq_fit import estimate, features, measure, select
from scripts.hq_model import Offer, compare
from scripts.hq_rows import flag_pair
from scripts.hq_trial import decide
from scripts.window_audit import worlds

MODEL = Path(__file__).parents[1] / "experiments" / "061.pt"


def case(key, name="hq"):
    r = json.loads(Path(__file__).with_name(name + "_cases.json").read_text())[key]
    return reconstruct([0] * 30 + r["own"], 0, r["first"], r["events"])


def test_visible_flag_and_threat_have_priority():
    assert compare(None, case("danger"), (52, 53)) is None
    v = case("452", "window")
    assert compare(None, v, (7, 8)) is None
    v = case("217")
    with pytest.raises(ValueError, match="illegal"):
        compare(None, v, (2, 2))
    board = list(v.board)
    board[1] = -11
    with pytest.raises(ValueError, match="unmasked"):
        compare(None, replace(v, board=tuple(board)), (2, 3))


def test_both_possible_flags_until_new_evidence():
    v = case("217")
    for h, b in worlds(v, 217):
        hit, sims = flag_pair(v, b, (2, 3), (2, 1))
        assert hit == (h == 3)
        for game in (sims[0], sims[3]):
            assert game.game.is_terminal() and game.game.get_rewards()[0] == 1
        with pytest.raises(ValueError):
            flag_pair(v, b, (2, 3), (2, 3))


@pytest.mark.skipif(not MODEL.is_file(), reason="needs local 061 checkpoint")
def test_same_offers_and_policy_on_different_armies():
    torch.set_num_threads(1)
    actor = load_actor(MODEL)
    v = case("217")
    offers = []
    for _, b in worlds(v, 90):
        u = Simulation(b, v.history).decision()
        old = choose(actor, u)
        assert old == (2, 3)
        o = compare(actor, u, old)
        assert o.other == (2, 1)
        _, sims = flag_pair(u, b, o.attack, o.other)
        a, _, _, d = finish(actor, sims)
        assert a == d == 1
        offers.append(o)
    assert len(offers) == 2 and offers[0] == offers[1]


def test_calibrated_flag_logit_antisymmetric():
    o = Offer((2, 1), (2, 3), 0.2, (0.1, 1, 0.4, 2), (0.2,))
    q = Offer(o.other, o.attack, 0.8, (0.4, 2, 0.1, 1), o.context)
    a, b = features(o)
    model = {"flag": np.ones(len(a)), "payoff": np.ones((len(b), 2))}
    assert estimate(model, o)[0] + estimate(model, q)[0] == pytest.approx(1)
    assert estimate(model, o, "raw")[0] == o.prior
    assert estimate(model, o, "flat")[0] == 0.5


def test_one_action_for_both_worlds_and_ties_keep_incumbent():
    o = Offer((2, 1), (2, 3), 0.9, (), ())
    assert select(o.other, o, (0.9, 1, -1), 0.1) == o.attack
    assert select(o.attack, o, (0.1, 1, -1), 0.1) == o.other
    for old in (o.attack, o.other):
        assert select(old, o, (0.5, 1, -1), 0) == old
        assert select(old, o, (0.55, 1, -1), 0.15) == old
    with pytest.raises(ValueError):
        select((3, 4), o, (0.5, 1, 0), 0)


def test_referee_can_change_score_but_never_decision(tmp_path):
    o = Offer((2, 1), (2, 3), 0.9, (0, 1), ())
    model = {"flag": [1, 0], "payoff": [[1, -1], [0, 0], [0, 0], [0, 0]]}
    # A repeated opportunity after divergence must not count again.
    for hit, gain in ((True, 1), (False, -1)):
        rows = [
            {
                "key": [1, 0, t, 0],
                "hit": hit,
                "scores": [1, 0, 0, 1],
                "offer": o._asdict(),
                "old": o.other,
            }
            for t in (20, 22)
        ]
        (tmp_path / "fake.hq").write_text("".join(json.dumps(r) + "\n" for r in rows))
        s = measure(model, tmp_path, ["fake"], "fit", 0.1)
        assert s["n"] == 2 and s["changes"] == 1 and s["net"] == gain


@pytest.mark.skipif(not MODEL.is_file(), reason="needs local 061 checkpoint")
def test_diversion_with_near_certain_commander_loss():
    torch.set_num_threads(1)
    actor = load_actor(MODEL)
    v = case("22")
    old = choose(actor, v)
    o = compare(actor, v, old)
    assert old == (6, 1) and o.other == (6, 8) and v.board[6] == 9
    x, y = features(o)
    # Force an estimated advantage of 0.1 for the alternative.
    model = {"margin": 0.075, "flag": np.zeros(len(x)), "payoff": np.zeros((len(y), 2))}
    model["payoff"][0, 1] = -0.2
    assert decide(actor, v, model, old, o, "fit")[0] == (6, 8)
    assert decide(actor, v, model, old, o, "guard")[0] == old
