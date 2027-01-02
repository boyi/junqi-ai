"""Private features, post-contact labels, and a skipped safe recapture."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random

import numpy as np
import pytest
import torch
from junqi._engine import Game

from junqi import challenge191
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models import retaliation203 as features
from junqi.models.flag_signal import draws
from junqi.models.reply_rate import Estimate, load
from junqi.search import engineer_delay, reclaim203, retaliate203
from junqi.search.advance140 import State
from junqi.search.evidence import Evidence
from junqi.search.sampling import supported
from scripts import armies203, fit203, fresh203, report203, samples203, score203
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player

ROOT = Path(__file__).resolve().parents[1]
NET = ROOT / "configs/reply203.json"
ATTACK = (46, 45)
CAMP = (46, 42)


def case():
    _, board, first = list(fresh203.openings())[6]
    b, f, _ = games.orient(board, first, [], 1)
    h = json.loads((ROOT / "tests/retaliation203.json").read_text())
    return b, f, h, reconstruct(private_setup(b, 0), 0, f, h)


@pytest.fixture(scope="module")
def base():
    if not all((ROOT / name).is_file() for name in challenge191.FILES):
        pytest.skip("requires frozen models")
    torch.set_num_threads(1)
    return player()


def test_capture_then_trade_is_not_a_survivor():
    e = [0, 46, 45, 1, -1, -1]
    assert samples203.actual([e], 0) == 0
    for result, truth in ((1, 1), (2, 0), (3, 2)):
        assert samples203.actual([e, [1, 40, 45, result, -1, -1]], 0) == truth
        assert samples203.actual([e, [1, 40, 41, result, -1, -1]], 0) == 0
        assert (
            samples203.actual([[0, 46, 45, 3, -1, -1], [1, 40, 45, result, -1, -1]], 0)
            == 0
        )


def test_rank_information_rejected_at_entry():
    _, _, _, v = case()
    b = list(v.board)
    b[45] = -1
    with pytest.raises(ValueError, match="unmasked"):
        features.describe(None, replace(v, board=tuple(b)), ATTACK)
    with pytest.raises(ValueError, match="eligible"):
        features.describe(None, v, CAMP)
    with pytest.raises(ValueError, match="survivor"):
        features.kills([(1, 4, 5, 1, 1, -1, -1)], 5)


def test_departing_counterattacker_can_open_the_railway():
    b = [0] * 60
    b[5], b[7], b[9] = 9, -13, -13
    assert features.can_retake(b, 7, 9, 7)
    assert not features.can_retake(b, 7, 9, 11)
    b[8] = 2
    assert not features.can_retake(b, 7, 9, 7)


def test_probability_is_conditioned_only_after_the_opportunity_estimate():
    model = Estimate(0.75, 0.0, (0.0,) * features.WIDTH)
    x = [0.4] + [0.0] * features.WIDTH
    assert model.conditional(x) == 0.5
    assert model.probabilities(x) == pytest.approx([0.3, 0.2])
    a = score203.scores(x, 1, 1, (model, model))
    assert a[0, 3:7] == pytest.approx([0.3, 0.2, 0.2, 0.4])
    assert a[1, 3:7] == pytest.approx([0.75, 0.5, 0.5, 1])
    assert a[1, 9] == pytest.approx(np.log(2))
    assert (score203.scores(x, 3, 0, (model, model))[1] == 0).all()
    assert score203.loss(np.array([1.0]), 0)[0][0] == pytest.approx(-np.log(1e-7))
    with pytest.raises(ValueError):
        score203.loss(np.array([1.1]), 1)
    with pytest.raises(ValueError):
        model.conditional(x[:-1])
    with pytest.raises(ValueError):
        model.probabilities([float("nan"), *x[1:]])
    with pytest.raises(ValueError):
        load({"constant": 0.5, "intercept": 0, "weights": [0.0]})
    with pytest.raises(ValueError):
        list(fit203.split(np.zeros((4, features.WIDTH + 4))))


def test_forecast_and_intervention_do_not_depend_on_hidden_army_or_seat(base):
    b, f, h, v = case()
    assert supported(Evidence(v.history))[45] == {1}
    net = score203.models(NET)
    expected = features.describe(base.actor.search, v, ATTACK)
    assert expected[0] == pytest.approx(1)
    assert net[0].weights[-len(features.EXTRA) :] == (0.0,) * len(features.EXTRA)
    selected = None
    for a in (b, *draws(v, 2, 203)):
        for args in unchanged(v, a, f, h):
            obs = reconstruct(*args)
            assert features.describe(base.actor.search, obs, ATTACK) == expected
            policy = retaliate203.Player(base, lambda _: True)
            m, state = policy.step(*args)
            assert state.promise.move == CAMP and m == rotate(CAMP, args[1])
            assert policy.step(*args)[0] == rotate(ATTACK, args[1])
            if selected is None:
                selected = policy.trial.option
            assert selected == policy.trial.option
            actual = retaliate203.Player(base, net[1].delay)
            chosen, _ = actual.step(*args)
            rules, risks = report203.decisions(selected, net)
            assert rules["context"] == (risks[2] >= 0.25)
            assert chosen == rotate(CAMP if rules["context"] else ATTACK, args[1])


def test_paired_extraction_and_forged_offer(base):
    b, f, h, _v = case()
    g = Game(b, f)
    for e in h:
        assert g.step(tuple(e[1:3])) == e
    line = h + [g.step(ATTACK), g.step((23, 29))]
    rng = Random(203)
    while not g.is_terminal():
        line.append(g.step(rng.choice(g.get_legal_actions())))

    def rows(a, s, z, only=None):
        return list(samples203.extract(a, s, z, base.actor.search, only=only))

    flipped = games.orient(b, f, line, 1)
    assert rows(b, f, line) == rows(*flipped)
    assert rows(b, f, line, 0) == rows(*flipped, 1)
    x, y, z = next(r[2:] for r in rows(b, f, line) if r[0] == len(h))
    assert y == 1 and z == 0
    raw = {"attack": ATTACK, "quiet": CAMP, "features": list(x)}
    r = {"option": raw, "ply": len(h) + 1}
    assert report203.check_option(base.actor, b, f, line, r).features == x
    raw["features"][0] = 0.0
    with pytest.raises(ValueError, match="proposal"):
        report203.check_option(base.actor, b, f, line, r)
    with pytest.raises(ValueError, match="incomplete"):
        rows(b, f, h)


def test_sure_take_from_105_public_plies():
    cases = list(armies203.jobs())
    assert len(cases) == 9
    old, new = armies203.PAIR
    for _, b, f, h, v in cases:
        assert reclaim203.alternatives(v) == {new: "free"}
        assert reclaim203.select(v, old) == new
        assert reclaim203.select(v, new) is None
        for args in unchanged(v, b, f, h):
            assert reclaim203.select(reconstruct(*args), old) == new
        g = Game(b, f)
        for e in h:
            assert g.step(tuple(e[1:3])) == e
        assert g.step(new)[3] == 1
        # An engineer can sometimes reach K5 but loses to the commander.
        for m in g.get_legal_actions():
            if m[1] == new[1]:
                other = Game(b, f)
                for e in h:
                    other.step(tuple(e[1:3]))
                other.step(new)
                assert other.step(m)[3] == 2


@pytest.mark.parametrize("busy", [True, False])
def test_only_one_immediate_reply_without_interrupting_plans(busy):
    class Base:
        def step(self, *args):
            return armies203.PAIR[0], State(base=object() if busy else None)

    _, b, f, h, _v = next(armies203.jobs())
    args = private_setup(b, 0), 0, f, h
    policy = reclaim203.Player(Base())
    assert policy.step(*args, State(base=object()))[0] == armies203.PAIR[0]
    assert not policy.changed
    assert policy.step(*args)[0] == armies203.PAIR[int(not busy)]
    assert policy.changed != busy
    assert policy.step(*args)[0] == armies203.PAIR[0]


def test_shelter_veto_consumes_trial_and_does_not_release_known_engineer(base):
    b, f, h, v = case()
    model = score203.models(NET)[1]
    proposal = retaliate203.Player.propose(base.actor, v, ATTACK)
    way = engineer_delay.route(v, proposal)
    assert way is not None and way[0] == 45 and way[-1] == 51
    assert v.board[51] == 11
    assert model.delay(proposal)
    for board in (b, *draws(v, 2, 20318)):
        for args in unchanged(v, board, f, h):
            p = engineer_delay.Player(base, model)
            move, state = p.step(*args)
            assert rotate(move, args[1]) == ATTACK
            assert p.trial.option == proposal
            assert state == p.trial.post
            assert p.step(*args) == (move, state)


def test_replay_a_known_engineer_through_the_vacated_camp():
    b, f, h, v = case()
    game = Game(b, f)
    for e in h:
        assert game.step(tuple(e[1:3])) == e
    assert game.step(CAMP)[3] == 0
    assert game.step((45, 46))[3] == 0
    assert game.step((16, 17))[3] == 0
    assert game.step((46, 51))[3] == 1
    assert v.board[51] == 11


def test_first_public_trade_in_both_seats(base):
    from scripts import first203, fresh202

    _, b, f = list(fresh202.openings())[1]
    events = json.loads((ROOT / "tests/reply203.json").read_text())
    a, t, h = games.orient(b, f, events[:46], 1)
    v = reconstruct(private_setup(a, 0), 0, t, h)
    before, after = (19, 14), (46, 41)
    assert reclaim203.alternatives(v)[after] == "remove"
    assert reclaim203.Player.propose(v, before) is None
    assert first203.possible(a, t, h + [[0, 19, 14, 0, -1, -1]])
    for army in (a, *draws(v, 2, 20347)):
        for args in unchanged(v, army, t, h):
            assert rotate(base.step(*args)[0], args[1]) == before
            p = first203.Trace(base)
            assert rotate(p.step(*args)[0], args[1]) == after
            assert p.intervention[:2] == (46, after)
            assert rotate(p.step(*args)[0], args[1]) == before


def test_verified_returns_policy_pair_in_factory_order(base):
    from scripts import first203, fresh202

    _, b, f = list(fresh202.openings())[1]
    events = json.loads((ROOT / "tests/reply203.json").read_text())
    a, t, h = games.orient(b, f, events, 1)
    y = games.ev.arena.result(a, t, h)
    result = first203.run(((1, 1, 1), a, t, h, y))
    k = result["ply"] - 1
    assert result["tail"][0][:3] != h[k][:3]
    assert games.ev.arena.result(a, t, h[:k] + result["tail"]) == result["score"]
