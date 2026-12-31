"""Only public events and the friendly army from batch 132."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.search import rail_alarm as rail
from scripts import partition_eval as pe
from scripts import rail_check as check

DATA = {
    d["game"]: d
    for d in json.loads(Path(__file__).with_name("rail_views.json").read_text())
}


@pytest.fixture(autouse=True)
def uniform(monkeypatch):
    monkeypatch.setattr(
        pe.cover, "neural_prior", lambda actor, v: [1.0] * len(v.actions)
    )


def proposal(i):
    d = DATA[i]
    v = reconstruct([0] * 30 + d["own"], 0, d["first"], d["history"])
    return rail.propose(None, v, tuple(d["old"]))


@pytest.mark.parametrize(
    ("i", "k", "arrival", "steps", "n"),
    [
        (5, 7, False, 18, 22),
        (70, 5, False, 14, 17),
        (84, 5, True, 14, 15),
        (116, 5, True, 10, 28),
    ],
)
def test_threat_is_conditional_but_the_defence_is_shared(i, k, arrival, steps, n):
    c = proposal(i)
    v = c.root
    assert c.signals == (rail.Signal(k, "arrival" if arrival else "rear"),)
    assert c.accept("stage") == arrival and c.accept("joint") and c.accept("wide")
    real = check.verify(c, check.sample(v, k))
    assert real["leaves"] == n and real["distance"] == steps and real["real"] == 1
    other = check.sample(v, k, 2)
    assert check.verify(c, other) == Counter({**real, "real": 0, "hits": 0})
    with pytest.raises(ValueError):
        check.trace(v, c.move, k)
    with pytest.raises(ValueError):
        check.ck.guard(v, c.old)
    assert not rail.propose(None, v, c.move)


def test_reopening_needs_both_vacated_squares():
    c = proposal(5)
    v = c.root
    assert not check.route(v.board, 7, 51)
    (b,) = rail.after(v, c.old, check.ck.position(v).known)
    path = check.route(b, 7, 51)
    assert path[:2] == (7, 6) and 34 in path and 32 in path
    assert not check.route(rail.reseal(b, 6, 11, 0, 0), 7, 51)
    assert not rail.reaches(rail.reseal(b, 6, 11, 0, 0), 7, 51)
    # In 70, a trade opened the destination as well as the source.
    c = proposal(70)
    (b,) = rail.after(c.root, c.old, check.ck.position(c.root).known)
    assert check.route(b, 5, 53)
    assert not check.route(rail.reseal(list(c.root.board), 13, 8, 3, 8), 5, 53)
    # Our original move opens a second exit via C1.
    assert check.route(rail.reseal(b, 13, 8, 3, 8), 5, 53)[:2] == (5, 10)


def test_rail_geometry_independent_of_enemy_identities():
    rng = Random(134)
    for k in range(30):
        for gate in (51, 53):
            for end in (0, 11, 2, -13):
                b = [rng.choice((0, 0, 0, 0, 0, 0, -13, 5)) for _ in range(60)]
                b[k], b[gate] = -13, end
                assert rail.reaches(b, k, gate) == bool(check.route(b, k, gate))


@pytest.mark.parametrize("rank", [1, 2, 11])
def test_protected_follow_up_after_every_actual_reply(rank):
    d = DATA[5]
    c = proposal(5)
    v = c.root
    board = check.sample(v, 7, rank)
    sim = check.ck.Simulation(board, v.history)
    sim.move(c.move)

    class Stub:
        actor = None

        def step(self, own, side, first, h, state):
            move = (
                c.old
                if len(h) == len(v.history)
                else reconstruct(own, side, first, h).actions[0]
            )
            return rotate(move, side), state

    for side in (0, 1):
        own = [0] * 30 + d["own"]
        h = d["history"]
        if side:
            own, h = own[::-1], list(map(reverse, h))
        player = pe.Player(Stub(), "joint", strategy=rail)
        first = d["first"] ^ side
        pending = object()
        assert player.step(own, side, first, h, pending) == (
            rotate(c.old, side),
            pending,
        )
        assert not player.offers
        move, state = player.step(own, side, first, h)
        assert move == rotate(c.move, side) and player.change == c
        for a in sim.decision().actions:
            branch = check.ck.Simulation(board, v.history)
            branch.move(c.move)
            branch.move(a)
            events = list(map(reverse, branch.prefix)) if side else list(branch.prefix)
            m, _ = player.step(own, side, first, h + events, state)
            assert check.ck.safe(check.ck.position(branch.decision()), rotate(m, side))


def test_guardrails():
    c = proposal(84)
    v = c.root
    s = rail.Signal(5, "front")
    assert s.accepts("wide") and not s.accepts("joint") and not s.accepts("stage")
    with pytest.raises(ValueError, match="unknown"):
        c.accept("invalid")
    with pytest.raises(ValueError, match="unmasked"):
        rail.propose(None, replace(v, board=(-2, *v.board[1:])), c.old)
    with pytest.raises(ValueError, match="illegal"):
        rail.propose(None, v, (0, 0))
    with pytest.raises(ValueError, match="stale"):
        pe.cover.finish(None, v, c.old, c)
    assert rail.propose(None, replace(v, quiet=66), c.old) is None


def test_low_weight_defers_the_rescue(monkeypatch):
    from types import SimpleNamespace

    import torch

    from scripts import rail_filter

    c = proposal(5)
    v = c.root
    rows = torch.ones((25, 12))
    actor = SimpleNamespace(search=SimpleNamespace(distribution=lambda e, h: rows))
    assert rail_filter.Screened.propose(actor, v, c.old) == c
    rows[:, 0] = 0.01
    assert rail_filter.Screened.propose(actor, v, c.old) is None
    assert rail.propose(actor, v, c.old) == c

    later = proposal(70)
    t = len(v.history)
    jumped = t + 2
    monkeypatch.setattr(rail_filter, "accept", lambda _, plan: plan == later)
    # No accepted trigger before the real change can be played retroactively.
    assert (
        rail_filter.reconsider("119", {}, actor, {t: c, t - 2: later}, {"at": t})
        is None
    )
    first = {"at": jumped}
    assert (
        rail_filter.reconsider("119", {}, actor, {t: c, jumped: later}, first) is first
    )


def test_playable_exercise_only_includes_visible_events():
    from scripts import rail_study

    (example,) = rail_study.exercises(proposal(5))
    assert set(example) == {"label", "lines"}
    lines = example["lines"]
    assert len({line[2][1:3] for line in lines}) == len(lines) == 22
    assert all(len(e) == 6 for line in lines for e in line)
    assert all(line[1][1:3] == (7, 51) and line[-1][3] == 4 for line in lines)


def test_saved_and_live_responses_compare_by_moves():
    from scripts.rail_report import comparable

    b = {
        "at": 100,
        "follow": ((25, 15), (25, 15)),
        "suffix": [[0, 55, 50, 0, -1, -1]],
        "score": 0.5,
    }
    disk = json.loads(json.dumps(b))
    assert comparable(b) == comparable(disk)
    disk["follow"][1][1] = 14
    assert comparable(b) != comparable(disk)
    assert comparable({**b, "follow": None}) != comparable(b)
    assert comparable({**b, "score": 0}) != comparable(b)


def test_resealing_a_bomb_trade_at_the_flag_entrance_keeps_a_mine_clearable():
    # B1 cannot get to K2 until we also move our own piece off C1.
    b = [0] * 60
    b[5] = b[6] = -13
    b[10] = 5
    assert not rail.reaches(b, 5, 51)
    b[10] = 0
    assert rail.combat(10, 11) == 3
    before_trade = rail.reseal(b, 46, 51, 3, 11)
    assert before_trade[46] == -13 and before_trade[51] == 11
    assert rail.reaches(before_trade, 5, 51)
    assert not rail.reaches(rail.reseal(b, 46, 51, 3, 4), 5, 51)
    assert b[51] == 0


def test_only_accepted_signals_contribute_to_each_modes_audit(monkeypatch):
    from types import SimpleNamespace

    from scripts import rail_report as report

    c = replace(
        proposal(5),
        signals=(
            rail.Signal(7, "arrival"),
            rail.Signal(8, "rear"),
            rail.Signal(1, "front"),
        ),
    )
    at = pe.cover.Evidence(c.root.history).at
    board = [-2] * 60
    board[at[8]] = -1

    def partition(d, actor, cells):
        weights = {7: 0.15, 8: 0.01, 1: 0.30}
        return tuple(SimpleNamespace(cell=k, weight=weights[k]) for k in cells), False

    def fake_verify(plan, army):
        found = any(army[at[s.source]] == -1 for s in plan.signals)
        return Counter(signals=len(plan.signals), real=int(found))

    monkeypatch.setattr(pe.cover, "partition", partition)
    monkeypatch.setattr(check, "verify", fake_verify)
    for mode, n, real in (
        ("stage", 1, 0),
        ("joint", 2, 1),
        ("wide", 3, 1),
        ("screened", 1, 0),
    ):
        counts = report.audit_signals(None, c, mode, board)
        assert (counts["signals"], counts["real"]) == (n, real)
        assert counts["engineer"] == 0
