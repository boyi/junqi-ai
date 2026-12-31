"""Regressions at four previously played decisions. Only one setup is stored."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.models import ambush
from junqi.models.ambush_net import Ambush, independent, predict
from junqi.models.policy import load_actor
from junqi.search import ambush as policy
from junqi.search.tree import Simulation
from scripts.ambush_rows import label
from scripts.ambush_trial import casualty
from scripts.fit_ambush import train
from scripts.recall_trial import verify
from scripts.window_audit import worlds

CASES = json.loads(Path(__file__).with_name("ambush_views.json").read_text())


def case(key):
    g = CASES[key]
    v = reconstruct([0] * 30 + g["own"], 0, g["events"][0][0], g["events"])
    return v, tuple(g["old"]), list(map(tuple, g["options"]))


@pytest.mark.parametrize("key", CASES)
def test_counterfactuals_and_seats(key):
    v, old, opts = case(key)
    assert ambush.offers(v) == opts
    revealed = key in ("exchange", "rail")
    assert (-12 in v.board) == revealed
    assert policy.eligible(v, old) == (not revealed)
    if revealed:
        assert policy.consider(None, None, v, old) == {}
    if key == "rail":
        assert len({tuple(ambush.sources(v, m)) for m in opts}) > 1
    elif key == "open":
        assert not ambush.sources(v, old)
    for _, army in worlds(v, 104):
        for m in opts:
            game = Simulation(army, v.history)
            b = game.game.get_global_state()[0]
            victim, back = label(list(b), m)
            game.move(m)
            if victim >= v.board[m[0]] or game.game.is_terminal():
                continue
            replies = game.decision()
            assert back == max(
                (
                    replies.board[i]
                    for i, j in replies.actions
                    if j == 59 - m[1] and replies.board[i] >= 2
                ),
                default=0,
            )

    path = Path("experiments/061.pt")
    if not path.exists():
        path = Path("junqi/web/tactic061.pt")
    if not path.exists():
        pytest.skip("requires 061")
    torch.set_num_threads(1)
    actor = load_actor(path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(104)
        nets = [Ambush().eval()]

    def choose(u, used):
        return ambush.inputs(actor, u), policy.decide(actor, nets, u, used, "joint")

    result = choose(v, False)
    assert result[1][0] == old
    verify(v, False, result, policy=choose)
    assert choose(v, True)[1] == (old, None)


def test_refuses_private_board():
    v, m, _ = case("exchange")
    b = list(v.board)
    b[m[1]] = -10
    u = replace(v, board=tuple(b))
    for fn, args in [
        (ambush.inputs, (None, u)),
        (policy.consider, (None, None, u, m)),
        (policy.decide, (None, None, u, False, "joint")),
    ]:
        with pytest.raises(ValueError, match="unmasked"):
            fn(*args)


def test_maximum_distribution():
    assert ambush.strongest([0.5, 0.5, 0], [0.25, 0.25, 0.5]) == [0.125, 0.375, 0.5]


def test_rank_exclusions_and_learning():
    torch.set_num_threads(1)
    x = torch.zeros(4, ambush.WIDTH)
    x[:, 7:10] = 1 / 3
    x[:, 18:21] = 1 / 3
    assert torch.allclose(independent(x).sum((1, 2)), torch.ones(4))
    rows = torch.cat(
        (torch.zeros(4, 8), torch.tensor([[8, 9], [9, 10], [10, 10], [10, 8]]), x), 1
    )
    with torch.random.fork_rng(devices=[]):
        net = Ambush()
        net.load_state_dict(train(rows, 104))
    p = predict([net], x)
    assert torch.allclose(p.sum((1, 2)), torch.ones(4))
    assert not p[:, 7, 8].any() and not p[:, 8, 9].any() and not p[:, :7].any()
    assert (p[:, 9, 10] > 0).all()
    with pytest.raises(ValueError):
        predict([net], x * 0)


def test_exchange_does_not_charge_equal_rank_twice():
    # Take a platoon, facing either a stronger defender, an equal, or a bomb.
    p = torch.zeros(4, 10, 11)
    p[0, 1, 9] = p[1, 1, 7] = p[2, 1, 10] = p[3, 9, 9] = 1
    c = [0.0] * 11
    c[2], c[7], c[10] = 0.25, 1, 0.5
    a, b, d, e = policy.price([7] * 4, p, c)
    assert (a.value, b.value, d.value, e.value) == (-0.75, 0.25, -0.25, -0.5)
    assert a.back == 1 and e.back == 0 and e.bomb == 1


def test_substitution_requires_defence_and_limits_loss():
    v, old, opts = case("exchange")
    (alt,) = [m for m in opts if v.board[m[0]] <= 6]
    p = {old: policy.Risk(0.5, 0, 0, -0.2), alt: policy.Risk(0.5, 0, 0.2, 0.05)}

    def choose(safe):
        return policy.select(v, old, p, safe, {alt: 1.0}, "relief")

    assert choose(set()) is None
    assert choose({alt}).move == alt
    p[alt] = p[alt]._replace(larger=0.26)
    assert choose({alt}) is None
    p[alt] = p[alt]._replace(larger=0.2, value=-0.15)
    assert choose({alt}) is None


def test_immediate_accounting():
    take = [0, 8, 7, 1]
    assert not casualty([take])
    assert casualty([take, [1, 9, 7, 3]])
    assert not casualty([take, [1, 9, 8, 1]])
    assert casualty([[0, 8, 7, 2]])


@pytest.mark.parametrize("key", ["15", "126", "552", "582"])
def test_raid_and_losing_chase(key):
    from junqi.search.ambush_guard import refutation

    data = json.loads(Path(__file__).with_name("ambush_guard.json").read_text())[key]
    v = reconstruct([0] * 30 + data["own"], 0, data["events"][0][0], data["events"])
    path = Path("experiments/061.pt")
    if not path.exists():
        path = Path("junqi/web/tactic061.pt")
    if not path.exists():
        pytest.skip("requires 061")
    actor = load_actor(path)

    def check(u, _):
        return refutation(actor, u, tuple(data["old"]), tuple(data["move"]))

    result = check(v, None)
    assert json.loads(json.dumps(result)) == data["reason"]
    verify(v, None, result, policy=check)


def test_shelter_cannot_leave_commander_for_bomb(monkeypatch):
    from junqi.agents import ambush as agent

    d = json.loads(Path(__file__).with_name("ambush_trade.json").read_text())
    v = reconstruct([0] * 30 + d["own"], 0, 1, d["events"])
    m = tuple(d["move"])
    assert v.board[34] == 9 and v.board[m[0]] == 7
    monkeypatch.setattr(agent, "guarded", lambda *_: (m, True, None))

    def policy(u, _):
        return agent.decide(None, None, u, False)

    result = policy(v, None)
    assert result[0] == tuple(d["old"]) and result[2].reply == (29, 34)
    verify(v, None, result, policy=policy)
