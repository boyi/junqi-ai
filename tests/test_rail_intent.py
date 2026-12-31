"""Only a friendly layout and public events, never the original enemy army."""

import json
from collections import Counter
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import rail_intent as ri
from junqi.search.paired_reply import check
from scripts import intent_eval as ev
from scripts import intent_report as report

DATA = json.loads(Path(__file__).with_name("rail_views.json").read_text())
ROWS = [[1.0] * 12 for _ in range(25)]


def test_shortest_rank_cycle_and_impossible_changes():
    old = {0: 1, 1: 2, 2: 3, 3: 4}
    options = {0: {1, 2}, 1: {2, 3, 4}, 2: {1, 3}, 3: {3, 4}}
    new = ri.change(old, options, 0, 2, Random(1))
    assert new == {0: 2, 1: 3, 2: 1, 3: 4}
    assert old == {0: 1, 1: 2, 2: 3, 3: 4}
    for target in (1, 4):
        with pytest.raises(ValueError):
            ri.change(old, options, 0, target, Random(2))
    with pytest.raises(ValueError):
        ri.change(old, {**options, 2: {3}}, 0, 2, Random(2))


def test_minimum_edits_against_brute_force_with_repeated_ranks():
    rng = Random(135)
    army = dict(enumerate([1, 1, 2, 3, 4]))
    for _ in range(36):
        options = {
            i: {r} | {k for k in range(1, 5) if rng.random() < 0.4}
            for i, r in army.items()
        }
        possible = [
            x
            for x in set(permutations(army.values()))
            if all(x[i] in options[i] for i in army)
        ]
        for target in options[0] - {1}:
            matches = [
                sum(x[i] != army[i] for i in army) for x in possible if x[0] == target
            ]
            if not matches:
                with pytest.raises(ValueError):
                    ri.change(army, options, 0, target, rng)
                continue
            x = ri.change(army, options, 0, target, rng)
            assert tuple(x.values()) in possible and x[0] == target
            assert sum(x[i] != army[i] for i in army) == min(matches)


@pytest.mark.parametrize("d", DATA, ids=lambda x: str(x["game"]))
def test_shared_private_view_and_independent_opponent_history(d):
    h = d["history"]
    own = [0] * 30 + d["own"]
    v = reconstruct(own, 0, d["first"], h)
    k = 7 if d["game"] == 5 else 5
    token = ri.Evidence(v.history).at[k]
    assert reconstruct(own[::-1], 1, d["first"] ^ 1, list(map(reverse, h))) == v
    pairs = list(ri.pairs(v, k, ROWS, 8))
    assert pairs == list(ri.pairs(v, k, ROWS, 8))
    for p, a, b in pairs:
        assert 0 < p < 1 and a[token] == 1 and b[token] != 1
        assert Counter(a.values()) == Counter(b.values())
        for army in (a, b):
            start = own.copy()
            for i, r in army.items():
                start[i] = -r
            other, observed = ri.opponent(v, army)
            assert other == reconstruct(private_setup(start, 1), 1, d["first"], h[:-1])
            assert observed == rotate(h[-1][1:3], 1)
            assert observed in other.actions
            check(other)
            assert ri.Simulation(start, v.history).decision() == v


def test_only_synthetic_observations_enter_search(monkeypatch):
    d = DATA[0]
    h = d["history"]
    own = [0] * 30 + d["own"]
    v = reconstruct(own, 0, d["first"], h)
    old = tuple(d["old"])
    observed = rotate(h[-1][1:3], 1)
    calls = []

    def refine(actor, other, prior):
        check(other)
        assert len(other.history) == len(h) - 1
        calls.append(other.board[52])
        return [int((m == observed) == (other.board[52] == 1)) for m in other.actions]

    def distribution(e, history):
        assert history == v.history
        return torch.ones(25, 12)

    actor = SimpleNamespace(
        search=SimpleNamespace(distribution=distribution, refine=refine)
    )
    monkeypatch.setattr(ri, "neural_prior", lambda _, v: [1.0] * len(v.actions))
    monkeypatch.setattr(ri.rail, "pick", lambda _, v, pool: min(pool))
    plan = ri.propose(actor, v, old)
    (d0,) = plan.readings
    assert d0.search == (8, 0) and calls[::2] == [1] * 8 and 1 not in calls[1::2]
    assert plan.accept("search") and plan.accept("belief")
    assert (
        ri.propose(
            actor, reconstruct(own[::-1], 1, d["first"] ^ 1, list(map(reverse, h))), old
        )
        == plan
    )
    with pytest.raises(ValueError, match="unmasked"):
        ri.read(actor, replace(v, board=(-4, *v.board[1:])), 7)
    with pytest.raises(ValueError):
        list(ri.pairs(v, 7, ROWS, 0))
    with pytest.raises(ValueError):
        list(ri.pairs(v, 7, [[0.0] * 12 for _ in range(25)], 1))
    t = len(h)
    branch = {"at": t, "suffix": [[0, *plan.move, 0, -1, -1]]}
    saved = {"offers": [ev.rail_eval.describe(plan)], "trials": {"joint": branch}}
    assert ev.available(saved, {t: plan}) == {t: branch}
    saved["trials"] = {"stage": branch}
    with pytest.raises(ValueError):
        ev.available(saved, {t: plan})


def test_votes_weak_evidence_and_smoothing():
    r = ri.Reading(7, 0.1, (2, 0), (2, 1), 16)
    assert r.accepts("search") and not r.accepts("policy")
    assert r.estimate("search") == pytest.approx(5 / 14)
    assert replace(r, search=(0, 0)).estimate("search") == pytest.approx(0.1)
    assert not replace(r, search=(0, 8)).accepts("belief")
    with pytest.raises(ValueError):
        r.accepts("x")


def test_calibration_uses_a_fixed_cell_and_layout_as_sampling_unit():
    a = ri.Reading(7, 0.25, (0, 0), (2, 2), 16)
    b = ri.Reading(8, 0.5, (2, 2), (0, 0), 16)
    cases = [([a, b], [1, 0]), None, ([a], [1]), None, ([b], [1]), None, None, None]
    table = report.calibration(cases, 4)
    assert table["n"] == 3 and table["groups"] == 2 and table["hits"] == 2
    assert table["prior"]["expected"] == 1.25
    assert table["search"]["ci"] == [0.0, 0.0]
