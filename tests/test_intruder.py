import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi.envs.game import reconstruct, rotate
from junqi.search import intruder
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.rescue import Defence
from scripts.recall_trial import verify


def case():
    data = json.loads(Path(__file__).with_name("intruder_view.json").read_text())
    own = [0] * 30 + data["own"]
    ev = data["events"]
    return data, own, ev, reconstruct(own, 0, ev[0][0], ev)


def assess(v, old):
    return intruder.decide(None, v, old, uniform=True)


def test_divert_army_from_the_far_end_before_flag_is_rushed():
    data, _, _, v = case()
    a = tuple(data["old"])
    q = assess(v, a)
    assert q.move == (5, 50)
    assert q.plan.ranks == (2, 3, 4, 5, 6, 7, 8, 10)
    assert q.saved == (4, 5, 6, 7, 8)
    assert q.mass == pytest.approx(5 / 9)
    verify(v, a, q, policy=assess)
    d = Defence(v)
    assert not d.check([a, q.move], 2, True)
    assert not d.check([a, q.move], 2, False)
    before = d.masks[:]
    assert intruder.losses(d, 52, d.guard.known[52], [a, q.move]) == {
        a: {1, 4, 5, 6, 7, 8},
        q.move: {1},
    }
    assert d.masks == before
    d.masks[52] &= ~(1 << 1)
    assert d.check([a, q.move], 2, True) == {q.move}


def test_joint_defence_required_even_when_individual_losses_improve(monkeypatch):
    data, _, _, v = case()
    a = tuple(data["old"])
    old = Defence.check

    def inconclusive(self, moves, depth, hold):
        if depth == 2 and hold and self.masks[52].bit_count() > 1:
            return set()
        return old(self, moves, depth, hold)

    monkeypatch.setattr(Defence, "check", inconclusive)
    assert assess(v, a) == intruder.Decision(a)


def test_threat_moves_to_another_cell_follow_exact_observation():
    data, own, ev, v = case()
    q = assess(v, tuple(data["old"]))
    extra = [[0, *q.move, 0, -1, -1], data["response"]]
    u = reconstruct(own, 0, 0, ev + extra)
    assert Evidence(u.history).at[51] == q.plan.token
    mistake = tuple(data["mistake"])
    answer = tuple(data["answer"])

    def follow(view, plan):
        return intruder.decide(None, view, mistake, plan)

    verify(u, q.plan, intruder.Decision(answer), policy=follow)
    assert intruder.decide(None, u, answer, q.plan) == intruder.Decision(answer)
    with pytest.raises(ValueError, match="stale"):
        follow(u, replace(q.plan, move=mistake))


def weights(mass):
    def distribution(e, _):
        out = torch.zeros((len(ORIGINS), 12))
        i = ORIGINS.index(e.at[52])
        out[i, 3] = mass
        out[i, 1] = 1 - mass
        out[i, 8] = 500  # dead commander, unsupported
        return out

    return SimpleNamespace(search=SimpleNamespace(distribution=distribution))


def test_ignore_weak_feint_and_renormalize_supported_ranks():
    data, _, _, v = case()
    a = tuple(data["old"])
    for mass in (0, 0.24):
        assert intruder.decide(weights(mass), v, a) == intruder.Decision(a)
    q = intruder.decide(weights(0.25), v, a)
    assert q.mass == 0.25 and q.move == (5, 50)
    with pytest.raises(ValueError, match="illegal"):
        assess(v, (5, 5))
    b = list(v.board)
    b[52] = -4
    with pytest.raises(ValueError, match="unmasked"):
        assess(replace(v, board=tuple(b)), a)


def test_black_player_keeps_state_for_own_side_only(monkeypatch):
    data, own, ev, _ = case()

    def flip(events):
        return [
            [
                1 - p,
                *rotate((i, j), 1),
                k,
                59 - y if y >= 0 else -1,
                59 - x if x >= 0 else -1,
            ]
            for p, i, j, k, x, y in events
        ]

    monkeypatch.setattr(intruder, "load_actor", lambda _: weights(0.5))
    monkeypatch.setattr(
        intruder,
        "probabilities",
        lambda actor, v: [int(m == tuple(data["old"])) for m in v.actions],
    )
    player = intruder.IntruderPlayer(None)
    move, plan = player.step(own[::-1], 1, 1, flip(ev))
    assert move == rotate((5, 50), 1)
    more = ev + [[0, *plan.move, 0, -1, -1], data["response"]]
    assert player.step(own[::-1], 1, 1, flip(more), plan) == (rotate((50, 51), 1), None)


def test_only_conditional_replies_remain_after_railway_advance():
    g = json.loads(Path(__file__).with_name("intruder_reply.json").read_text())
    own = [0] * 30 + g["own"]
    events = g["events"]
    first = events[0][0]
    v = reconstruct(own, 0, first, events)
    old = tuple(g["old"])
    # Five possible ranks, but the extra defence only covers the regiment.
    assert Defence(v).guard.known[46] == {4, 5, 6, 7, 8}
    assert assess(v, old) == intruder.Decision(old)

    def distribution(e, _):
        out = torch.zeros((len(ORIGINS), 12))
        i = ORIGINS.index(e.at[46])
        out[i, 3:8] = torch.tensor([0.2, 0.3, 0.2, 0.2, 0.1])
        return out

    actor = SimpleNamespace(search=SimpleNamespace(distribution=distribution))
    q = intruder.decide(actor, v, old)
    assert q.move == (10, 50) and q.saved == (5,) and q.plan.ranks == (4, 5)
    assert tuple(g["response"][0][1:3]) == q.move
    u = reconstruct(own, 0, first, events + g["response"])
    d = Defence(u)
    assert not d.check(u.actions, 1, True)
    assert Evidence(u.history).at[51] == q.plan.token
    d.masks[51] = (1 << 4) | (1 << 5)
    assert d.check(u.actions, 1, True) == {(50, 51)}

    def follow(view, plan):
        return intruder.decide(actor, view, tuple(g["mistake"]), plan)

    answer = intruder.Decision(tuple(g["answer"]))
    assert answer.move == (50, 51)
    verify(u, q.plan, answer, policy=follow)
