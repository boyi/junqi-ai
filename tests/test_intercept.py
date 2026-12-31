"""Use only the surviving player's own setup and public transcript."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from junqi._engine import interceptions, rail_hold, rail_sorties

from junqi.challenge119 import reverse
from junqi.envs.game import View, reconstruct
from junqi.search import intercept as policy
from scripts import intercept_check as audit
from scripts import intercept_eval as trial


def view(n=98, game=21):
    r = json.loads(Path(__file__).with_name(f"intercept_{game}.json").read_text())
    h = r["events"][:n]
    own = [0] * 30 + r["own"]
    v = reconstruct(own, 0, r["first"], h)
    assert v == reconstruct(own[::-1], 1, r["first"] ^ 1, [reverse(x) for x in h])
    return v


def next_view(v, m, a):
    h = list(map(policy.event, v.history)) + [(0, *m, 0, -1, -1), (1, *a, 0, -1, -1)]
    return reconstruct(policy.opening(v), 0, h[0][0], h)


@pytest.fixture(autouse=True)
def priors(monkeypatch):
    monkeypatch.setattr(policy, "neural_prior", lambda actor, v: [0] * len(v.actions))


def test_the_move_before_the_railway_entry():
    v = view()
    old = 16, 11
    p = policy.propose(None, v, old)
    assert p.move == (16, 15) and not p.full
    assert not audit.covers(audit.ck.position(v), p.move, 3)
    assert policy.propose(None, v, old, full_only=True) is None
    assert set(p.raids) == {(13, j) for j in (8, 9, 14, 19)}
    assert p.remaining((1, 13, 19, 0, -1, -1, -1)) == 2
    assert p.remaining((1, 13, 19, 1, -1, -1, -1)) == 1
    assert replace(p, full=True).remaining((1, 2, 7, 0, -1, -1, -1)) == 2
    totals = audit.verify(p)
    assert totals["leaves"] == totals["flag"] == 264
    assert totals["third"] == 4
    with pytest.raises(ValueError, match="route stopped"):
        audit.trace(v, p.move, (13, 19))


def test_detour_cannot_be_a_high_officer():
    v = next_view(view(), (16, 15), (13, 19))
    d = policy.Defence(v)
    safe = policy.holds(d, v.actions, 2)
    assert safe == {(15, j) for j in range(30, 51, 5)}
    assert safe == {m for m in v.actions if rail_hold(v.board, d.masks, v.quiet, m)}
    assert not d.check(v.actions, 2, True)
    for m in safe:
        assert audit.ck.guard(v, m)
        assert policy.finish(None, v, m, 2) == m
    assert policy.finish(None, v, (15, 10), 2) in safe
    assert not policy.holds(d, [(15, 10)], 2)


def test_decisions_independent_of_whether_it_is_an_engineer():
    v = view()
    actual = []
    for rank in (1, 2):
        b = audit.rail.sample(v, 13, rank)
        u = audit.ck.Simulation(b, v.history).decision()
        assert u == v
        actual.append(policy.propose(None, u, (16, 11)))
    assert actual[0] is not None and actual[0] == actual[1]


def test_fail_closed_on_bad_inputs():
    v = view()
    d = policy.Defence(v)
    m = 16, 11
    b = list(v.board)
    b[13] = -1
    with pytest.raises(ValueError):
        policy.propose(None, replace(v, board=tuple(b)), m)
    with pytest.raises(ValueError):
        rail_sorties(b, d.masks, v.quiet, m)
    with pytest.raises(ValueError):
        policy.propose(None, v, (16, 19))
    with pytest.raises(ValueError):
        interceptions(v.board, d.masks, v.quiet, [(16, 55)], 1)
    with pytest.raises(ValueError):
        policy.finish(None, v, m, 3)
    with pytest.raises(ValueError):
        trial.Player("none")
    assert not policy.eligible(replace(v, quiet=66), m)
    assert not rail_sorties(v.board, d.masks, 66, m)


def test_do_not_feed_the_known_commander(monkeypatch):
    v = view(88, 99)
    g = policy.Defence(v).guard
    assert g.known[8] == {9}
    assert (13, 9) in g.hangs
    monkeypatch.setattr(
        policy,
        "neural_prior",
        lambda actor, v: [2 * (m == (13, 9)) + (m == (13, 14)) for m in v.actions],
    )
    p = policy.propose(None, v, (13, 17))
    assert p.full and p.move == (13, 9)
    q = policy.propose(None, v, (13, 17), guarded=True)
    assert q.move == (13, 14) and q.move not in g.hangs
    assert audit.ck.guard(v, q.move)
    assert policy.propose(None, v, (13, 17), prefer_safe=True) == q
    assert audit.covers(audit.ck.position(v), q.move, 3)


def test_a_visible_signal_commits_us_to_a_real_defence(monkeypatch):
    class Simple:
        actor = None

        def step(self, own, seat, first, h, state):
            return ((16, 11) if len(h) == 98 else (15, 10)), None

    monkeypatch.setattr(trial.pe, "controller", lambda name: Simple())
    player = trial.Player("guarded")
    v = view()
    own, first, h = (
        policy.opening(v),
        v.history[0][0],
        list(map(policy.event, v.history)),
    )
    assert player.step(own, 0, first, h) == ((16, 15), None)
    with pytest.raises(ValueError, match="changed pending"):
        player.step(own, 0, first, h + [(0, 16, 11, 0, -1, -1), (1, 13, 19, 0, -1, -1)])
    a, _ = player.step(
        own, 0, first, h + [(0, 16, 15, 0, -1, -1), (1, 13, 19, 0, -1, -1)]
    )
    assert a[1] in range(30, 51, 5) and player.actions[-1]["depth"] == 2
    assert player.pending[-1] == 1


def test_exit_must_not_leave_the_rail_attack_open():
    v = view(141, 72)
    assert policy.escape(v, (6, 7)) == (6, 11)
    assert not audit.ck.safe(audit.ck.position(v), (6, 7))
    assert audit.ck.safe(audit.ck.position(v), (6, 11))
    assert not policy.sorties(policy.Defence(v), (6, 11))
    u = view(142, 71)
    d = policy.Defence(u)
    pool = [m for m in u.actions if not u.board[m[1]] and m in d.guard.allowed]
    assert policy.holds(d, pool, 1) == {(7, 13)}
    assert policy.sorties(d, (7, 13))
    assert policy.escape(u, (7, 12)) is None


def test_station_vacated_only_by_the_original_move(monkeypatch):
    # An officer enters an empty HQ. The engineer can now use its
    # previous square. Moving the other officer instead leaves it occupied.
    b = [0] * 60
    b[1], b[8], b[13], b[16], b[51], b[56] = -12, 5, -13, 3, 11, 12
    masks = [0] * 60
    masks[1], masks[13] = 1 << 12, (1 << 1) | (1 << 5)
    v = View(tuple(b), (False,) * 60, 0, tuple(policy.moves(b, 0)))
    old, other, raid = (8, 3), (16, 15), (13, 8)
    assert raid in rail_sorties(b, masks, 0, old)

    def position(v):
        return audit.ck.State(
            list(v.board), {1: frozenset({12}), 13: frozenset({1, 5})}, 0
        )

    monkeypatch.setattr(audit.ck, "position", position)
    assert audit.trace(v, old, raid)[(*old, 0)][0] == raid
    with pytest.raises(ValueError, match="bad premise"):
        audit.trace(v, other, raid)
    _, q = next(audit.ck.advance(position(v), other))
    assert q.board[raid[1]] == 5 and 1 in dict(audit.ck.replies(q))[raid]
    monkeypatch.setattr(
        policy, "reconstruct", lambda *_: pytest.fail("invented quiet move")
    )
    assert policy.staged(v, other, [raid])
