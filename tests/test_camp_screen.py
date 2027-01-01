"""Regression on the defender's private setup and public events only."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from junqi import challenge119
from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.search import camp_screen as screen
from scripts import partition_check as ck
from scripts import rail_check, screen_eval
from scripts import screen_audit as audit

CASE = Path(__file__).with_name("screen86.json")
OLD = (41, 36)
NEW = (41, 46)
PATHS = ((51, 53),)


def position(seat=0):
    row = json.loads(CASE.read_text())
    assert set(row) == {"own", "first", "events"} and len(row["own"]) == 30
    own = [0] * 30 + row["own"]
    h = row["events"]
    return (
        own[::-1] if seat else own,
        seat,
        row["first"] ^ seat,
        list(map(reverse, h)) if seat else h,
    )


def test_only_guaranteed_two_capture_threat():
    v = reconstruct(*position())
    assert v == reconstruct(*position(1)) and v.board[50] == -13
    assert ck.position(v).known[50] == {8}
    assert screen.exposed(v, OLD, {8}) == PATHS == tuple(audit.routes(v, OLD, 8))
    assert not screen.exposed(v, OLD, {7, 8})
    assert not screen.exposed(v, NEW, {8})
    assert not screen.exposed(v, OLD, {5, 8})
    with pytest.raises(ValueError, match="illegal"):
        screen.propose(None, v, (41, 41))


def test_camp_must_reach_both_squares_and_all_paths():
    v = reconstruct(*position())
    assert screen.ready(v, NEW, PATHS, 8)
    assert not screen.ready(v, OLD, PATHS, 8)
    assert not screen.ready(v, (41, 40), PATHS, 8)
    assert not screen.ready(v, NEW, (*PATHS, (52, 53)), 8)
    for i in [51, 53]:
        b = list(v.board)
        b[i] = 11
        assert not screen.exposed(replace(v, board=tuple(b)), OLD, {8})


def test_real_exchange_in_each_seat_after_resampling():
    _, _, f, h = position()
    v = reconstruct(*position())
    b = rail_check.sample(v, 50, 8)
    q = screen.Screen(NEW, PATHS, 3)
    for args in audit.unchanged(v, b, f, h):
        audit.trade(b, f, h, q, 51, args[1])


@pytest.mark.parametrize("seat", [0, 1])
def test_do_not_cancel_pending_plans_or_intervene_twice(monkeypatch, seat):
    class Base:
        actor = None
        post = screen.play.State()

        def step(self, *args):
            return rotate(OLD, seat), self.post

    args = position(seat)
    base = Base()
    player = screen.Player(base, same_piece=True)
    pending = screen.play.Pending
    protected = screen.play.State(warned=True)
    monkeypatch.setattr(screen, "propose", lambda *_: screen.Screen(NEW, PATHS, 3))
    a, s = player.step(*args)
    assert rotate(a, seat) == NEW and s == pending(considered=True)
    for prior in [s, pending(protected)]:
        a, r = player.step(*args, prior)
        assert rotate(a, seat) == OLD and r.considered
    base.post = protected
    a, r = player.step(*args)
    assert rotate(a, seat) == OLD and r == pending(protected, True)
    base.post = screen.play.State()
    monkeypatch.setattr(screen, "propose", lambda *_: screen.Screen((47, 46), PATHS, 3))
    a, r = player.step(*args)
    assert rotate(a, seat) == OLD and r.considered


@pytest.mark.skipif(
    not all((CASE.parents[1] / p).is_file() for p in challenge119.FILES),
    reason="frozen 140 checkpoints",
)
def test_first_divergence_and_real_policy_in_both_seats():
    ev = screen_eval.ev
    ev.web.setup()
    base = ev.web.player
    for seat in (0, 1):
        args = position(seat)
        v = reconstruct(*args)
        old, post = base.step(*args)
        assert post == screen.play.State() and rotate(old, seat) == OLD
        assert screen.propose(base.actor, v, OLD) == screen.Screen(NEW, PATHS, 3)
        for same in (False, True):
            m, s = screen.Player(base, same_piece=same).step(*args)
            assert rotate(m, seat) == NEW and s.considered
    own, _, f, h = position()
    assert screen_eval.find(base.actor, own, f, h + [[0, *OLD, 0, -1, -1]]) == (
        27,
        screen.Screen(NEW, PATHS, 3),
    )
