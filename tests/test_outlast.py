"""Masked two-mover decisions, continuation discipline and value estimation."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.models import outlast as value
from junqi.search import outlast as p
from junqi.search import outlast_pressure as pressure
from scripts import active_check, outlast_report, outlast_rows
from scripts.outlast_pressure import closing
from scripts.partition_check import position

FIXTURES = Path(__file__).with_name("outlast149.json")


def args(key, seat=0):
    r = json.loads(FIXTURES.read_text())[key]
    assert set(r) == {"first", "events", "own"} and len(r["own"]) == 30
    assert all(x >= 0 for x in r["own"]) and all(len(e) == 6 for e in r["events"])
    own = [0] * 30 + r["own"]
    h = r["events"]
    return (
        own[::-1] if seat else own,
        seat,
        r["first"] ^ seat,
        list(map(reverse, h)) if seat else h,
    )


def priority(actor, v):
    return [float(m in actor) for m in v.actions]


@pytest.mark.parametrize(
    ("key", "old", "new", "choices", "extra"),
    [
        ("138b-29", (20, 5), (20, 50), 1, False),
        ("139-36", (42, 36), (15, 21), 8, True),
        ("138-5", (11, 7), (11, 6), 14, True),
        ("137-72", (39, 9), (52, 46), 1, False),
    ],
)
def test_two_origins_all_responses_and_seat(monkeypatch, key, old, new, choices, extra):
    monkeypatch.setattr(p.active.p, "neural_prior", priority)
    v = reconstruct(*args(key))
    assert v == reconstruct(*args(key, 1))
    assert len({i for i, _ in v.actions}) == 2 and not p.active.exposed(v)
    q = p.propose([new], v, old)
    assert q == p.Rescue(old, new, choices, extra)
    s = position(v)
    assert outlast_rows.public_risk(s, old)[1] == p.hazards(v, old, s.known)
    assert not outlast_rows.public_risk(s, new)[1]
    assert active_check.certify(s, old, 1, extra=False) is None
    assert active_check.certify(s, new, 2, extra=extra)


def test_blocked_piece_cannot_be_counted_as_another_mover():
    v = reconstruct(*args("139-36"))
    old = (42, 36)
    reduced = replace(v, actions=tuple(a for a in v.actions if a[0] == 42))
    assert len(reduced.actions) > 1 and p.propose(None, reduced, old) is None
    assert p.propose(None, replace(v, quiet=65), old) is None
    with pytest.raises(ValueError, match="unmasked"):
        p.propose(None, replace(v, board=(*v.board[:11], -8, *v.board[12:])), old)
    with pytest.raises(ValueError, match="illegal"):
        p.propose(None, v, (0, 1))


def test_quiet_restriction_and_mixed_occupancy(monkeypatch):
    v = reconstruct(*args("137-72"))
    q = p.Rescue((39, 9), (52, 46), 1, False)
    real = (12, 7)
    u = pressure.next_view(v, q.old, real)
    assert closing(u) and not p.active.options(
        p.active.p.Defence(u), u.actions, 1, False
    )
    assert not closing(pressure.next_view(v, q.move, (48, 52)))
    b = p.after(list(v.board), *q.old)
    actions = (real, (4, 9))
    weights = torch.zeros((2, 10))
    weights[:, 1] = torch.tensor([0.3, 0.7])
    monkeypatch.setattr(value, "contacts", lambda *_: (b, actions, weights))
    pred = pressure.forecast(None, None, v, q)
    assert pred.replies == (real,) and pred.mass == pytest.approx(0.3)
    assert pressure.intervene([0.01, 0], pred.mass)
    assert not pressure.intervene([0.01, -0.1], pred.mass)


@pytest.mark.parametrize("seat", [0, 1])
def test_commitment_then_hand_back_to_base(monkeypatch, seat):
    monkeypatch.setattr(p.active.p, "neural_prior", priority)
    own, _, f, h = args("138b-29", seat)
    n = len(h)

    class Base:
        actor = ((20, 50), (50, 30))
        post = p.State()

        def step(self, own, seat, first, history, state):
            move = (20, 5) if len(history) == n else (50, 5)
            return rotate(move, seat), self.post

    base = Base()
    policy = p.Player(base)
    move, one = policy.step(own, seat, f, h)
    assert rotate(move, seat) == (20, 50) and one.used
    with pytest.raises(ValueError, match="stale"):
        policy.step(own, seat, f, h, one)
    extra = [(0, 20, 50, 0, -1, -1), (1, 28, 26, 0, -1, -1)]
    later = h + (list(map(reverse, extra)) if seat else extra)
    base.post = p.State(early=True)
    changed, two = policy.step(own, seat, f, later, one)
    assert rotate(changed, seat) == (50, 30) and two.used and two.plan is None
    assert two.base == p.State()
    assert policy.step(own, seat, f, h, two)[0] == rotate((20, 5), seat)
    assert policy.step(own, seat, f, h)[0] == rotate((20, 5), seat)
    base.post = p.State()
    denied = p.Player(base, lambda *_: False)
    raw, s = denied.step(own, seat, f, h)
    assert rotate(raw, seat) == (20, 5) and s.used and not s.plan
    assert (
        policy.step(own, seat, f, h, p.active.Pending(p.State(warned=True)))[0] == raw
    )


def test_three_reply_survival_keeps_a_final_defence(monkeypatch):
    monkeypatch.setattr(p.active.p, "neural_prior", priority)
    own, seat, f, h = args("139-36")
    actor = [(15, 21)]
    base = SimpleNamespace(actor=actor, step=lambda *_: ((42, 36), p.State()))
    policy = p.Player(base)
    m, a = policy.step(own, seat, f, h)
    assert m == (15, 21)
    h.extend([(0, 15, 21, 0, -1, -1), (1, 11, 17, 0, -1, -1)])
    next_move, b = policy.step(own, seat, f, h, a)
    assert next_move == (42, 36) and b.plan.remaining == 1


def test_paired_fit_uses_only_training_games_and_shrinks():
    x = np.zeros((2, value.WIDTH))
    y = [1, 0]
    weights = value.fit(x, y)
    assert weights[0] == pytest.approx(1 / 6)
    assert value.decide("learned", x[0], weights)
    assert not value.decide("learned", x[0], -weights)
    assert not value.decide("risk", [0.249])
    assert value.decide("risk", [0.25])
    assert not value.decide("rollout", [0, value.MARGIN])
    with pytest.raises(ValueError, match="training"):
        outlast_report.learn([{"group": "149"}])
    with pytest.raises(ValueError):
        value.fit(x, [float("nan"), 0])
    with pytest.raises(ValueError):
        value.fit(x[:, :-1], y)


def test_taken_armies_never_overlap():
    groups = list(outlast_report.GROUPS.values())
    assert not set(groups[0]) & set(groups[1])
    assert set(groups[2]).isdisjoint(groups[0] + groups[1])


@pytest.mark.parametrize("seat", [0, 1])
def test_after_j5_j4_do_not_abandon_flag(monkeypatch, seat):
    own, _, f, h = args("149b-45", seat)

    def raw(move):
        return rotate(move, seat)

    def prior(_, v):
        return [{(51, 46): 2, (13, 19): 1}.get(m, 0) for m in v.actions]

    monkeypatch.setattr(p.active.p, "neural_prior", prior)
    base = SimpleNamespace(
        actor=None,
        step=lambda *a: (raw((51, 53) if len(a[3]) == 104 else (13, 7)), p.State()),
    )
    safe = p.Player(base, extend=True)
    m, s = safe.step(own, seat, f, h)
    assert m == raw((9, 13)) and s.plan.remaining == 2
    line = [(0, 9, 13, 0, -1, -1), (1, 49, 48, 0, -1, -1)]
    h.extend(map(reverse, line) if seat else line)
    old, _ = p.Player(base).step(own, seat, f, h, s)
    new, plan = safe.step(own, seat, f, h, s)
    assert old == raw((51, 46)) and new == raw((13, 19)) and plan.plan.remaining == 1
    v = reconstruct(own, seat, f, h)
    options = p.active.options(p.active.p.Defence(v), v.actions, 1, True)
    assert len(options) == 6 and (51, 46) not in options
    assert active_check.certify(position(v), (13, 19), 1, extra=True)
    assert active_check.certify(position(v), (51, 46), 1, extra=True) is None
