"""Delayed advances from two complete public transcripts."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from junqi._engine import reply_reserve

from junqi.envs.game import reconstruct
from junqi.search import reserve
from scripts import exits_check, exits_eval

policy = reserve.p


def position(n):
    path = "intercept_21.json" if n == 21 else "exits_39.json"
    r = json.loads(Path(__file__).with_name(path).read_text())
    h = r["events"]
    if n == 21:
        h = h[:78] + [[0, 10, 15, 0, -1, -1], [1, 53, 58, 1, -1, -1]]
    return [0] * 30 + r["own"], h


@pytest.fixture(autouse=True)
def priors(monkeypatch):
    monkeypatch.setattr(policy, "neural_prior", lambda actor, v: [0] * len(v.actions))


def test_waiting_is_an_attack_too():
    own, h = position(21)
    v = reconstruct(own, 0, 0, h)
    p = reserve.propose(None, v, (15, 21), True)
    assert p.strict() and p.move == (15, 40)
    assert p.before.cost() == (7, 7, 0) and p.after.cost() == (0, 1, 0)
    assert p.remaining((1, 13, 19, 0, -1, -1)) == 2
    for m, n in ((p.old, 7), (p.move, 0)):
        counts = exits_check.table(v, m)
        assert counts["branches"] == 23 and counts["gaps"] == n
    for r in (1, 2):
        b = exits_check.audit.rail.sample(v, 13, r)
        u = exits_check.ck.Simulation(b, v.history).decision()
        assert reserve.propose(None, u, p.old, True) == p


def test_backup_choice_is_separate_from_removing_a_gap():
    own, h = position(39)
    v = reconstruct(own, 0, h[0][0], h)
    assert reserve.propose(None, v, (25, 30), False) is None
    p = reserve.propose(None, v, (25, 30), True)
    assert p.move == (25, 40) and not p.strict()
    assert p.before.gaps == p.after.gaps
    assert p.before.cost() == (3, 8, 0) and p.after.cost() == (3, 5, 0)
    assert p.remaining((1, 6, 5, 0, -1, -1)) == 1
    assert p.remaining((1, 6, 5, 2, -1, -1)) == 2


def test_pending_plan_carries_the_promised_depth(monkeypatch):
    own, h = position(21)

    class Base:
        actor = None

        def step(self, own, seat, first, line, state):
            return ((15, 21) if len(line) == 80 else (40, 35)), None

    monkeypatch.setattr(exits_eval.ev.pe, "controller", lambda _: Base())
    player = exits_eval.Player(False)
    before = reconstruct(own, 0, 0, h[:78])
    player.actions = [{"at": 78}]
    player.pending = (before, (10, 15), 1)
    move, _ = player.step(own, 0, 0, h)
    assert move == (15, 40) and player.actions[-1]["depth"] == 1
    h = h + [[0, *move, 0, -1, -1], [1, 13, 19, 0, -1, -1]]
    v = reconstruct(own, 0, 0, h)
    m, _ = player.step(own, 0, 0, h)
    assert player.actions[-1]["depth"] == 2 and policy.holds(policy.Defence(v), [m], 2)


def test_reject_undisclosed_rank_or_incomplete_search(monkeypatch):
    own, h = position(21)
    v = reconstruct(own, 0, 0, h)
    d = policy.Defence(v)
    b = list(v.board)
    b[13] = -1
    with pytest.raises(ValueError):
        reserve.propose(None, replace(v, board=tuple(b)), (15, 21), True)
    for board, quiet, m in (
        (b, 0, (15, 21)),
        (v.board, 68, (15, 21)),
        (v.board, 0, (15, 14)),
    ):
        with pytest.raises(ValueError):
            reply_reserve(board, d.masks, quiet, m)
    assert reply_reserve(v.board, d.masks, v.quiet, (15, 5)) is None
    monkeypatch.setattr(reserve, "reply_reserve", lambda *args: None)
    assert reserve.propose(None, v, (15, 21), True) is None


def test_renewal_waits_for_a_live_guarantee(monkeypatch):
    own, h = position(21)

    class Base:
        actor = None

        def step(self, own, seat, first, line, state):
            return (15, 21), None

    monkeypatch.setattr(exits_eval.ev.pe, "controller", lambda _: Base())
    player = exits_eval.Player(False, renew=True)
    # Without a pending promise, 139 itself can intercept at this node.
    # Isolate the additional decision from that independent intervention.
    monkeypatch.setattr(policy, "propose", lambda *args, **kwargs: None)
    player.actions = [{"at": 66}]
    v = reconstruct(own, 0, 0, h)
    p = reserve.propose(None, v, (15, 21), True)
    assert p.strict() and not p.after.gaps
    assert player.step(own, 0, 0, h)[0] == (15, 21) and player.waiting
    before = reconstruct(own, 0, 0, h[:78])
    player.pending = (before, (10, 15), 1)
    assert player.step(own, 0, 0, h)[0] == p.move and not player.waiting


def test_only_a_full_repair_can_start_renewal(monkeypatch):
    own, h = position(21)
    v = reconstruct(own, 0, 0, h)
    p = reserve.propose(None, v, (15, 21), True)
    partial = replace(p, after=replace(p.after, gaps=frozenset([((0, 5), 0)])))
    assert partial.strict()

    class Base:
        actor = None

        def step(self, own, seat, first, line, state):
            return (15, 21), None

    monkeypatch.setattr(exits_eval.ev.pe, "controller", lambda _: Base())
    monkeypatch.setattr(reserve, "propose", lambda *args: partial)
    player = exits_eval.Player(False, renew=True)
    player.actions = [{"at": 78}]
    player.pending = (reconstruct(own, 0, 0, h[:78]), (10, 15), 1)
    assert player.step(own, 0, 0, h)[0] == (15, 21) and player.waiting
    early = exits_eval.Player(False, early=True)
    early.actions = [{"at": 78}]
    early.pending = (reconstruct(own, 0, 0, h[:78]), (10, 15), 1)
    assert early.step(own, 0, 0, h)[0] == partial.move and not early.waiting
