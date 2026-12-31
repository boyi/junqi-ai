"""Causal features, legal paired armies and continuation targets."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct
from junqi.search import rail_decision as rd
from junqi.search import rail_timing as timing
from scripts import timing_report as report
from scripts import timing_study as study

CASES = json.loads(Path(__file__).with_name("intent_misses.json").read_text())


def cheap(monkeypatch):
    monkeypatch.setattr(timing.rail, "pick", lambda actor, v, pool: min(pool))
    monkeypatch.setattr(
        timing.gain, "neural_prior", lambda actor, v: [1.0] * len(v.actions)
    )
    return SimpleNamespace(
        search=SimpleNamespace(distribution=lambda ev, h: torch.ones(25, 12))
    )


@pytest.mark.parametrize(
    ("row", "cell", "results"),
    zip(CASES, [10, 9, 5], [(0,), (1, 2, 3), (3,)], strict=True),
)
def test_both_seats_and_all_defensive_replies(monkeypatch, row, cell, results):
    actor = cheap(monkeypatch)
    own = [0] * 30 + row["own"]
    first = row["first"]
    h = row["history"]
    v = reconstruct(own, 0, first, h)
    back = reconstruct(own[::-1], 1, 1 - first, list(map(reverse, h)))
    m = tuple(row["old"])
    c = timing.propose(actor, v, m)
    assert c == timing.propose(actor, back, m)
    assert c.signals[0].source == cell
    assert c.signals[0].results == results
    assert timing.features(actor, c)[-2] == int(not study.late.affordable(c))
    assert report.search.partition_check.guard(v, c.move)
    assert len(study.exercises(c)) == sum(len(q.results) for q in c.signals)
    # No possible blocking move can be mistaken for another open route.
    assert timing.propose(actor, v, c.move) is None
    exposed = replace(v, board=(-1, *v.board[1:]))
    with pytest.raises(ValueError, match="unmasked"):
        timing.propose(actor, exposed, m)
    with pytest.raises(ValueError, match="unmasked"):
        timing.features(actor, replace(c, root=exposed))
    offer = json.loads(json.dumps(report.data.describe(actor, c)))
    assert report.verify_node(actor, own, first, h + [[0, *m, 0, -1, -1]], offer) == c
    offer["x"][0] += 0.1
    with pytest.raises(ValueError, match="features"):
        report.verify_node(actor, own, first, h + [[0, *m, 0, -1, -1]], offer)


def test_joint_inventory_rules_out_eating_another_engineer(monkeypatch):
    row = CASES[2]
    v = reconstruct([0] * 30 + row["own"], 0, row["first"], row["history"])
    src, dst = row["old"]
    ev = timing.Evidence(v.history)
    cells = timing.rail.Defence(v).guard.known
    # Construct a tightly constrained assignment with just one free engineer.
    # Both live squares support it but they cannot take the last copy together.
    board = study.hypothetical(v, (src, dst), 5, 3)
    a, b = ev.at[5], ev.at[dst]
    assert board[a] == -1 and board[b] != -1 and 1 in cells[dst]
    ev.options = {i: {-board[i]} for i in ev.options}
    ev.options[a] = ev.options[b] = {1, -board[b]}
    assert timing.outcomes(v, (src, dst), ev, {dst: ev.options[b]}, 5) == (3,)


def example(g, first, after):
    x = {"x": [1.0]}
    return rd.Example(
        g, {"": x, "0": x, "1": x}, {"00": 0.0, "10": first, "01": 1.0, "11": after}
    )


def test_cross_fitting_keeps_the_other_initiative_out():
    # Group one likes the second defence. Both records in group zero must
    # use that preference, no matter how many negative examples they contain.
    a = example(0, 1.0, 0.0)
    a = replace(a, scores={"00": 1.0, "01": 0.0, "10": 1.0, "11": 0.0})
    b = example(1, 0.0, 0.0)
    rows = [a, a, a, b]
    out = list(rd.targets(rows, 2))
    assert [e.group for e, _ in out] == [0, 0, 0, 1]
    assert [y for _, y in out] == [0.0] * 4
    other = replace(a, scores={"00": 1.0, "01": 0.0, "10": 0.5, "11": 0.5})
    assert next(rd.targets([other, a, a, b], 2))[1] == 0.5
    with pytest.raises(ValueError):
        list(rd.targets(rows, 1))
    with pytest.raises(ValueError):
        rd.learn([a])


def test_first_model_values_the_option_to_wait():
    # Saving immediately scores a half point. Waiting and then saving wins.
    rows = [example(k, 0.5, 0.5) for k in range(10)]
    model = rd.Policy.load(json.loads(json.dumps(rd.learn(rows).dump())))
    nodes = rows[0].nodes
    assert model.decide("single", nodes) == "10"
    assert model.decide("timing", nodes) == "01"
    assert model.decide("timing", {"": nodes[""]}) == "00"
    assert model.decide("timing", {**nodes, "1": {"x": [float("nan")]}}) == "01"
    assert model.decide("timing", {}) == "00"
    assert model.decide("both", nodes) == "11"
    for k in ["first", "wait", "base"]:
        assert model.decide(k, nodes) == {"first": "10", "wait": "01", "base": "00"}[k]
    with pytest.raises(ValueError):
        model.accept("timing", [1.0], "10")
    with pytest.raises(ValueError):
        model.accept("unknown", [1.0], "")


def test_paths_follow_branch_specific_times_and_missing_children():
    lines = {
        "1": {"at": 2, "suffix": [5, 6, 7, 8], "score": 1.0},
        "11": {"at": 4, "suffix": [9, 10], "score": 0.5},
    }
    row = {"base": 0.0, "lines": lines}
    h = [1, 2, 3, 4]
    assert report.data.path(h, row, "11") == [1, 2, 5, 6, 9, 10]
    assert report.data.path(h, row, "01") == h
    assert [report.data.outcome(row, k) for k in report.KEYS] == [0.0, 1.0, 0.0, 0.5]
    with pytest.raises(ValueError):
        report.data.outcome(row, "1")
    with pytest.raises(ValueError, match="overlapping"):
        report.separate({1}, {2, 3}, {3})


def test_declined_heavy_attacks_can_be_revisited():
    reserve = {"x": [1, 0]}
    cheap = {"x": [0, 1]}
    assert study.late.reuse({"nodes": {"": reserve, "0": reserve}}) is None
    assert study.late.reuse({"nodes": {"": reserve, "0": cheap}}) == "01"
    assert study.late.reuse({"nodes": {"": cheap, "1": reserve}}) == "10"
    assert study.late.reuse({"nodes": {"": reserve}}) == "00"


def test_keep_the_attack_at_ply_87_on_a_possible_trade(monkeypatch):
    from scripts import timing_pressure as rule

    actor = cheap(monkeypatch)
    r = json.loads(Path(__file__).with_name("rail_pressure.json").read_text())
    h = r["history"]
    own = [0] * 30 + r["own"]
    v = reconstruct(own, 0, r["first"], h)
    back = reconstruct(own[::-1], 1, r["first"] ^ 1, list(map(reverse, h)))
    m = tuple(r["old"])
    assert len(h) == 86 and m == (9, 8)
    c = timing.propose(actor, v, m)
    assert c == timing.propose(actor, back, m)
    assert c.signals[0].results == (3,)
    pressure = rule.rail_pressure
    assert pressure.preserve(v, m, c.signals)
    conflict = replace(c.signals[0], possible=(3,))
    assert not pressure.preserve(v, m, (*c.signals, conflict))
    assert not pressure.preserve(v, m, ())
    assert not pressure.chance(v, c.move)
    with pytest.raises(ValueError):
        pressure.chance(replace(v, board=(-2, *v.board[1:])), m)
    model = SimpleNamespace(accept=lambda *a: True)
    assert not rule.choose(model, actor, c, "1")
    node = report.data.describe(actor, c)
    row = {"nodes": {"": node}, "lines": {}}
    for suffix in ([], [[0, *m, 3, -1, -1]], [[0, *m, 1, -1, -1]]):
        assert rule.decision(model, own, r["first"], h + suffix, row) == "00"
