"""127/24. Only the initial friendly army and public prefix are fixtures."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.search import partition_cover as cover
from junqi.search.evidence import ORIGINS
from junqi.search.tree import Simulation
from scripts import partition_check as ck
from scripts import partition_eval as pe
from scripts import partition_report as report
from scripts import partition_study as study
from scripts import partition_window as window

OLD = (10, 5)
SAVE = (10, 50)
data = json.loads(Path(__file__).with_name("partition_view.json").read_text())
OWN = [0] * 30 + data["own"]
H = data["events"]
V = reconstruct(OWN, 0, 1, H)


@pytest.fixture
def actor(monkeypatch):
    monkeypatch.setattr(cover, "neural_prior", lambda actor, v: [1.0] * len(v.actions))
    rows = torch.ones((25, 12))
    return SimpleNamespace(
        search=SimpleNamespace(distribution=lambda e, h: rows), rows=rows
    )


def test_condition_is_a_threat_not_a_prediction_of_the_outcome(actor):
    c = cover.propose(actor, V, OLD)
    assert c.move == SAVE and c.old == OLD and c.holds_three
    assert c.peak("equal").ranks == (4, 5, 6, 7)
    assert c.peak("belief").weight == pytest.approx(4 / 7)
    assert c.accept("strict") and not c.unavoidable
    assert ck.verify(c) == {"covered": 18, "conditions": 4, "leaves": 120, "flag": 120}
    with pytest.raises(ValueError):
        ck.guard(V, OLD)
    with pytest.raises(ValueError, match="refutation"):
        ck.verify(replace(c, old=SAVE))
    with pytest.raises(ValueError, match="policy"):
        c.accept("invalid")
    actor.rows[:, 1] = 100.0
    next_c = cover.propose(actor, V, OLD)
    assert next_c.accept("equal") and not next_c.accept("belief")
    assert next_c.move == SAVE and next_c.root == c.root


def test_danger_union_uses_full_inventory_and_never_adds_overlapping_mass(actor):
    v = reconstruct(OWN, 0, 0, [])
    d = cover.Defence(v)
    all_engineers = {i: [1] for i in ORIGINS if 1 in d.guard.known[i]}
    risks, forced = cover.partition(d, actor, all_engineers)
    assert forced and sum(x.weight for x in risks) > 1
    partial = dict(list(all_engineers.items())[:5])
    risks, forced = cover.partition(d, actor, partial)
    assert not forced and sum(x.weight for x in risks) > 0.25
    assert not cover.Cover(v, *v.actions[:2], risks, forced, False).accept("belief")
    actor.rows.zero_()
    with pytest.raises(ValueError, match="weights"):
        cover.partition(d, actor, partial)


@pytest.mark.parametrize("rank", [2, 4, 7, 10])
def test_same_rescue_for_both_seats_and_every_legal_reply(actor, rank):
    c = cover.propose(actor, V, OLD)
    board = ck.draw(V, c.risks[0], rank, 13200 + rank)
    assert (report.realized(c, board) == "via_flag") == (rank in c.risks[0].ranks)
    sim = Simulation(board, V.history)
    sim.move(SAVE)

    class Stub:
        def step(self, own, side, first, h, state):
            if len(h) == len(H):
                return rotate(OLD, side), None
            view = reconstruct(own, side, first, h)
            return rotate(view.actions[0], side), None

    stub = Stub()
    stub.actor = actor
    for side in (0, 1):
        own, h = (OWN[::-1], list(map(reverse, H))) if side else (OWN, H)
        player = pe.Player(stub, "belief")
        m, state = player.step(own, side, 1 ^ side, h)
        assert rotate(m, side) == SAVE and player.change == c
        for reply in sim.decision().actions:
            s = Simulation(board, V.history)
            s.move(SAVE)
            s.move(reply)
            events = list(map(reverse, s.prefix)) if side else list(s.prefix)
            m, _ = player.step(own, side, 1 ^ side, h + events, state)
            assert ck.safe(ck.position(s.decision()), rotate(m, side))


def test_wrong_seat_stale_and_masked_arguments(actor):
    c = cover.propose(actor, V, OLD)
    with pytest.raises(ValueError, match="stale"):
        cover.finish(actor, V, OLD, c)
    with pytest.raises(ValueError, match="unmasked"):
        cover.propose(actor, replace(V, board=(-2, *V.board[1:])), OLD)
    with pytest.raises(ValueError, match="illegal"):
        cover.propose(actor, V, (0, 0))
    with pytest.raises(ValueError, match="unsupported"):
        ck.draw(V, c.risks[0], 9, 13204)
    assert cover.propose(actor, replace(V, quiet=66), OLD) is None


def test_exercise_does_not_publish_the_enemy_army(actor):
    examples = study.exercises(cover.propose(actor, V, OLD))
    assert len(examples) == 4
    for ex in examples:
        assert set(ex) == {"label", "lines"}
        assert len(ex["lines"]) == 30
        assert len({line[2][1:3] for line in ex["lines"]}) == 30
        assert all(len(e) == 6 for line in ex["lines"] for e in line)
        assert all(line[-1][3] == 4 for line in ex["lines"])


def test_window_keeps_preexisting_plan_and_safe_move(actor):
    pending = object()

    class Stub:
        def step(self, own, side, first, h, state):
            return OLD, state

    stub = Stub()
    stub.actor = actor
    p = window.Player(stub)
    assert p.step(OWN, 0, 1, H, pending) == (OLD, pending) and p.change is None
    assert window.extend(actor, V, SAVE) == SAVE


@pytest.mark.parametrize(("name", "old"), [("single", (30, 33)), ("race", (32, 8))])
def test_last_source_veto_keeps_original_state_and_future_decisions(actor, name, old):
    from scripts import partition_gate

    record = json.loads(Path(__file__).with_name(f"partition_{name}.json").read_text())
    own = [0] * 30 + record["own"]
    h = record["events"]
    v = reconstruct(own, 0, 0, h)
    assert partition_gate.single(v)
    assert not partition_gate.single(V)
    c = cover.propose(actor, v, old)
    assert c and c.accept("belief")

    class Stub:
        def step(self, own, seat, first, events, state):
            return rotate(old, seat), state

    stub = Stub()
    stub.actor = actor
    for s in (0, 1):
        player = partition_gate.Player(stub)
        side_h = list(map(reverse, h)) if s else h
        side_own = own[::-1] if s else own
        assert player.step(side_own, s, s, side_h) == (rotate(old, s), None)
        assert player.veto == c and not player.change
        marker = object()
        assert player.step(side_own, s, s, side_h, marker) == (rotate(old, s), marker)


def test_retrospective_checks_every_turn_and_true_condition_after_play(actor):
    from scripts import partition_audit as audit

    c = cover.propose(actor, V, OLD)
    d = c.risks[0]
    board = ck.draw(V, d, 4, 13204)
    s = ck.position(V)
    fixed = ck.State(s.board, {**s.known, d.cell: frozenset({4})}, s.quiet)
    lines = ck.exercise(board, V, OLD, ck.refute(fixed, OLD), 0)
    events = H + list(map(list, lines[0]))
    offers = list(audit.decisions(actor, OWN, 1, events))
    assert offers[-1].root == c.root and offers[-1].move == SAVE
    counts = audit.count(actor, {"board": board, "first": 1}, events)
    assert counts["short_games"] == counts["via_flag"] == 1
    assert counts["threats"] == len(offers)


def test_window_checks_the_final_move_and_the_intermediate_repair():
    # New batch game 30, move 76. A two-turn repair was extended to three.
    first = [0, [30, 25], [13, 8], 2]
    second = [0, [13, 8], [36, 31], 3]
    line = [[0, 36, 31, 0, -1, -1]]
    assert window.chains(line, [first, second])[0] == [
        ((30, 25), (13, 8), 2),
        ((13, 8), (36, 31), 3),
    ]
    with pytest.raises(ValueError, match="final move"):
        window.chains(line, [first])
    with pytest.raises(ValueError, match="broken"):
        window.chains(line, [first, [0, [13, 9], [36, 31], 3]])
    with pytest.raises(ValueError, match="broken"):
        window.chains(line, [first, [0, [13, 8], [36, 31], 2]])
