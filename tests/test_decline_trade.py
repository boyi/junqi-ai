"""A losing attack is not forced just because it could be an equal exchange."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from junqi import challenge119, challenge140
from junqi.challenge119 import reverse
from junqi.envs.game import Memory, reconstruct, rotate
from junqi.search import decline_trade as policy
from junqi.search import trade_value as critic
from scripts import active_check as check
from scripts import exchange_eval as ev

ROOT = Path(__file__).parents[1]
OLD = (5, 7)


def position():
    r = json.loads((ROOT / "tests/trade_114.json").read_text())
    return [0] * 30 + r["own"], r["first"], r["events"]


def test_outcome_set_matters_more_than_the_highest_possible_rank():
    assert policy.uncertain(2, {2, 5})
    assert policy.uncertain(2, {5, 10})
    assert not policy.uncertain(2, {2, 10})
    assert not policy.uncertain(10, {3, 7, 9})
    assert not policy.uncertain(2, {3, 5})
    assert not policy.uncertain(2, {1, 2, 5})
    assert not policy.uncertain(1, {1, 5, 11})
    assert not policy.uncertain(2, {2, 3, 12})


def test_certificate_and_alternative_transport():
    own, f, h = position()
    v = reconstruct(own, 0, f, h)
    s = check.ck.position(v)
    assert s.known[7] == set(range(2, 8))
    assert check.certify(s, OLD, 2) is None
    assert not policy.long_exit(v, (5, 11))
    assert policy.long_exit(v, (5, 10))
    for m in ((5, 10), (5, 11)):
        proof = check.certify(s, m, 2)
        assert proof[1] >= proof[2] > 0


def test_no_hidden_input_or_illegal_candidate():
    own, f, h = position()
    v = reconstruct(own, 0, f, h)
    b = list(v.board)
    b[7] = -5
    with pytest.raises(ValueError, match="unmasked"):
        policy.propose(None, replace(v, board=tuple(b)), OLD)
    with pytest.raises(ValueError, match="illegal"):
        policy.propose(None, v, (5, 5))
    assert policy.propose(None, v, (5, 11)) is None
    assert policy.propose(None, replace(v, quiet=65), OLD) is None


@pytest.mark.parametrize(
    "protect", ["danger", "probes", "forced", "can_win", "attack", "unsafe"]
)
def test_mandatory_tactics_survive(monkeypatch, protect):
    own, f, h = position()
    v = reconstruct(own, 0, f, h)
    p = policy.active.p
    if protect == "attack":
        monkeypatch.setattr(p, "prove", lambda *_: (2, [OLD]))
    elif protect == "can_win":
        monkeypatch.setattr(
            p.blockade, "analyze", lambda *_: type("Win", (), {"can_win": True})
        )
    elif protect == "unsafe":
        monkeypatch.setattr(p, "neural_prior", lambda actor, u: [1] * len(u.actions))
        monkeypatch.setattr(policy.active, "options", lambda *_: [])
    else:
        d = p.Defence(v)
        setattr(d.guard, protect, {OLD})
        monkeypatch.setattr(p, "Defence", lambda _: d)
    assert policy.propose(None, v, OLD) is None


@pytest.mark.skipif(
    not all((ROOT / name).is_file() for name in challenge119.FILES),
    reason="frozen challenge checkpoints",
)
@pytest.mark.parametrize(("reach", "destination"), [(False, 11), (True, 10)])
def test_blind_replacement_and_both_seats(reach, destination):
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    own, f, h = position()
    choice = ev.audit(base, own, f, h, OLD, reach)
    assert choice == policy.Retreat(OLD, (5, destination), tuple(range(2, 8)), 2)
    p = policy.player(base, reach=reach)
    for seat in (0, 1):
        army, events = (own[::-1], list(map(reverse, h))) if seat else (own, h)
        args = army, seat, f ^ seat, events
        a, s = p.step(*args, None)
        assert rotate(a, seat) == choice.move
        assert s.used and s.plan.remaining == 2
        a, s = p.step(*args, policy.active.Pending(used=True))
        assert rotate(a, seat) == OLD and s.used and not s.plan


@pytest.mark.parametrize(
    ("group", "old", "move", "risk"),
    [
        ("147", (49, 19), (49, 48), "exposed"),
        ("145", (5, 6), (5, 11), "route"),
        ("145", (5, 6), (5, 10), "route"),
    ],
)
def test_do_not_open_a_rail_or_lose_a_route(group, old, move, risk):
    r = json.loads((ROOT / "tests/trade_cover.json").read_text())[group]
    own = [0] * 30 + r["own"]
    f, h = r["first"], r["events"]
    v = reconstruct(own, 0, f, h)
    known = policy.active.p.Defence(v).guard.known
    q = policy.Retreat(
        old, move, tuple(sorted(known[old[1]])), policy.mobile(v.board, 0)
    )
    assert policy.cost(v, q) == risk
    if risk == "exposed":
        before = policy.outlast.threats(v.board, known)
        assert (19, 54, 7) in policy.outlast.hazards(v, move, known) - before

    class Base:
        actor = None

        def step(self, army, seat, first, events, pending):
            return rotate(old, seat), policy.active.State()

    for side in (0, 1):
        actor = policy.player(Base(), reach=move == (5, 10), protect=True)
        actor.proposal = lambda a, view, m: q
        army, events = (own[::-1], list(map(reverse, h))) if side else (own, h)
        a, state = actor.step(army, side, f ^ side, events)
        assert rotate(a, side) == old and state.used and state.plan is None
        a, post = actor.step(army, side, f ^ side, events, state)
        assert post == state and rotate(a, side) == old


def test_attack_afterstates_are_exactly_the_two_public_results():
    own, f, h = position()
    v = reconstruct(own, 0, f, h)
    q = policy.Retreat(OLD, (5, 10), tuple(range(2, 8)), 2)
    _, rows = critic.outcomes(v, q)
    for side in (0, 1):
        for m, result, x in zip((OLD, OLD, q.move), (2, 3, 0), rows, strict=True):
            a = Memory(own[::-1] if side else own, side, f ^ side)
            for e in [*h, [0, *m, result, -1, -1]]:
                a.push(reverse(e) if side else e)
            board = a.board[::-1] if side else a.board
            assert critic.value.vector(board, tuple(a.history), a.quiet) == x
    with pytest.raises(ValueError, match="support"):
        critic.outcomes(v, replace(q, ranks=(2, 3)))
    b = list(v.board)
    b[5] = 9
    with pytest.raises(ValueError, match="commander"):
        critic.outcomes(replace(v, board=tuple(b)), q)


def test_trade_is_weighted_by_its_probability_and_the_veto_has_priority(monkeypatch):
    own, f, h = position()
    v = reconstruct(own, 0, f, h)
    q = policy.Retreat(OLD, (5, 10), tuple(range(2, 8)), 2)
    gate = critic.Gate(None, [])
    estimate = critic.Forecast(0.25, 0, 1, 0.4)
    assert estimate.gain() == pytest.approx(0.15)
    monkeypatch.setattr(critic, "forecast", lambda *_: estimate)
    assert gate(v, q)
    estimate = replace(estimate, probability=0.5)
    assert not gate(v, q)
    estimate = replace(estimate, probability=0, retreat=critic.value.MARGIN)
    assert not gate(v, q)
    estimate = replace(estimate, retreat=1)
    monkeypatch.setattr(critic.trade, "protected", lambda *_: False)
    assert not gate(v, q)


def test_retry_keeps_the_value_requirement_and_consumes_a_veto(monkeypatch):
    r = json.loads((ROOT / "tests/trade_cover.json").read_text())["153"]
    own = [0] * 30 + r["own"]
    f, h = r["first"], r["events"]
    v = reconstruct(own, 0, f, h)
    old = (9, 6)

    class Base:
        actor = None

        def step(self, army, seat, first, events, pending):
            return rotate(old, seat), policy.active.State()

    def prior(actor, u):
        assert u == v
        return [int(m == (9, 13)) * 2 + int(m == (9, 14)) for m in u.actions]

    monkeypatch.setattr(policy.active.p, "neural_prior", prior)
    a = critic.candidate(None, v, old, retry=False)
    b = critic.candidate(None, v, old, retry=True)
    assert a.move == (9, 14) and policy.cost(v, a) == "route"
    assert b.move == (9, 13) and policy.cost(v, b) is None
    p = critic.player(Base(), [], retry=True)
    estimate = critic.Forecast(0.5, 0.3, 0.5, 0.5)
    monkeypatch.setattr(critic, "forecast", lambda *_: estimate)
    for seat in (0, 1):
        setup = own[::-1] if seat else own
        events = list(map(reverse, h)) if seat else h
        args = setup, seat, f ^ seat, events, None
        estimate = replace(estimate, retreat=0.5)
        m, post = p.step(*args)
        assert rotate(m, seat) == b.move and post.used and post.plan.remaining == 2
        estimate = replace(estimate, retreat=0.41)
        m, post = p.step(*args)
        assert rotate(m, seat) == old and post.used and post.plan is None
