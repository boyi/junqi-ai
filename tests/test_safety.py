"""Only the acting player's setup and pre-move public events are fixtures."""

import json
from pathlib import Path
from random import Random

import pytest

from junqi.agents.inference import probabilities
from junqi.audit_tactics import inspect_deep
from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.safety import choices, correct
from junqi.web.service import OPTIONAL
from scripts.build_verified import build
from scripts.safe_replay import alternate

CASES = json.loads(Path(__file__).with_name("safety_cases.json").read_text())


def position(case, side):
    events = case["events"]
    own = [0] * 30 + case["own"]
    if side:

        def flip(i):
            return 59 - i if i >= 0 else i

        own.reverse()
        events = [
            [1 - p, flip(i), flip(j), result, flip(b), flip(r)] for p, i, j, result, r, b in events
        ]
    return reconstruct(own, side, events[0][0], events)


@pytest.mark.parametrize("key", CASES)
def test_correct_despite_zero_prior_and_colour_swap(key):
    case = CASES[key]
    v = position(case, 0)
    assert position(case, 1) == v
    old = tuple(case["old"])
    assert inspect_deep(v, old)[key] == 1
    allowed = choices(v)
    assert allowed and old not in allowed
    assert all(not inspect_deep(v, a)[key] for a in allowed)
    prior = [float(m == old) for m in v.actions]
    weights = correct(v, prior, prior)
    assert sum(weights) == 1 and v.actions[weights.index(1)] in allowed
    assert correct(v, weights, prior) == weights


def test_build_rejects_wrong_baseline(tmp_path):
    path = tmp_path / "base.pt"
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="016"):
        build(path, tmp_path / "output.pt")


@pytest.mark.parametrize("key", CASES)
def test_different_hidden_setups_same_public_prefix(key):
    v = position(CASES[key], 1)
    worlds = list(alternate(v, Random(441)))
    assert len({tuple(b) for b, _ in worlds}) >= 2
    assert all(other == v for _, other in worlds)
    # Exercise the actual search even in a checkout without the optional 016 file.
    path = OPTIONAL["TACTIC-035"]
    if path.exists():
        actor = load_actor(path)
        assert actor.search.verify
    else:
        actor = load_actor(path.with_name("tactic010.pt"))
        actor.search.verify = True
    dist = probabilities(actor, v)
    assert sum(dist) == pytest.approx(1)
    assert v.actions[dist.index(max(dist))] in choices(v)
    assert probabilities(actor, worlds[0][1]) == probabilities(actor, worlds[1][1]) == dist


def test_reserve_has_two_forward_files_but_only_one_forward_engineer():
    from junqi._engine import Game

    from junqi.envs.game import bucket, deal

    rng = Random(443)
    forward = set()
    for _ in range(100):
        board = deal(rng, "test", "reserve", "reserve")
        Game(board, 0)
        for half in (board[30:], [-x for x in board[:30][::-1]]):
            assert bucket(half) == 9
            assert half[:5].count(1) == 1
            assert half[5:10].count(10) == 1
            assert half[10:25].count(10) == 1
            assert half[54 - half.index(12)] not in (1, 8, 9)
            forward.add(half.index(1))
    assert forward == {1, 3}


LINES = json.loads(Path(__file__).with_name("safety_lines.json").read_text())


@pytest.mark.parametrize("key", LINES)
def test_short_winning_lines_are_not_discarded_by_search(key):
    from junqi.search.attack import prove
    from junqi.search.evidence import Evidence
    from junqi.search.guard import Guard

    case = LINES[key]
    v = position(case, 0)
    assert v == position(case, 1)
    expected = tuple(case["winning"])
    depth, line = prove(v, Guard(v, Evidence(v.history)).known)
    assert depth == case["depth"] and line == [expected]
    assert choices(v) == {expected}
    assert tuple(case["old"]) not in line
    for model, move in (
        ("TACTIC-016", "old"), ("TACTIC-035", "winning"), ("TACTIC-037", "winning"),
        ("TACTIC-039", "winning"),
        ("TACTIC-044", "winning"),
        ("TACTIC-045", "winning"),
        ("TACTIC-051", "winning"),
        ("TACTIC-061", "winning"),
        ("TACTIC-062", "winning"),
    ):
        if OPTIONAL[model].is_file():
            weights = probabilities(load_actor(OPTIONAL[model]), v)
            assert v.actions[weights.index(max(weights))] == tuple(case[move])


def test_trial_varies_only_ai_opening_and_does_not_change_016(monkeypatch):
    from junqi.web import service

    rng = Random(421)
    monkeypatch.setattr(service, "SystemRandom", lambda: rng)
    for model in ("TACTIC-016", "TACTIC-035", "TACTIC-037", "TACTIC-039", "TACTIC-044", "TACTIC-045", "TACTIC-051", "TACTIC-061", "TACTIC-062"):
        monkeypatch.setitem(service.BUNDLED, model, OPTIONAL[model])
        for side in (0, 1):
            counts = set()
            for _ in range(32):
                b = service.Match(side, 1 - side, model).initial
                half = b[30:] if side else [-x for x in b[:30][::-1]]
                counts.add((half[:5].count(1), half[5:10].count(10)))
            assert counts == ({(1, 1), (2, 2)} if model != "TACTIC-016" else {(2, 2)})


def test_keep_officer_if_equally_short_win_avoids_known_mine():
    from junqi.search.attack import prove
    from junqi.search.evidence import Evidence
    from junqi.search.guard import Guard

    case = json.loads(Path(__file__).with_name("safety_mine.json").read_text())
    v = position(case, 0)
    assert v == position(case, 1)
    guard = Guard(v, Evidence(v.history))
    depth, lines = prove(v, guard.known)
    assert depth == 3 and set(lines) == {(7, 2), (7, 6), (7, 12), (7, 13)}
    assert guard.known[6] == {11} and v.board[7] == 8
    assert choices(v) == {(7, 12), (7, 13)}
    old = tuple(case["old"])
    assert inspect_deep(v, old)["losing_attack"]
    weights = [float(a == old) for a in v.actions]
    new = correct(v, weights, weights)
    assert v.actions[new.index(max(new))] in choices(v)
    if OPTIONAL["TACTIC-035"].is_file():
        weights = probabilities(load_actor(OPTIONAL["TACTIC-035"]), v)
        assert v.actions[weights.index(max(weights))] in choices(v)


def test_keep_sacrifice_when_all_proved_lines_must_clear_the_rail():
    from junqi.search.attack import prove
    from junqi.search.evidence import Evidence
    from junqi.search.guard import Guard

    case = json.loads(Path(__file__).with_name("safety_clearance.json").read_text())
    v = position(case, 1)
    guard = Guard(v, Evidence(v.history))
    depth, lines = prove(v, guard.known)
    assert depth == 3
    assert choices(v) == set(lines) == {(5, 0), (5, 6)}
    assert set(lines) <= guard.losses
    assert tuple(case["old"]) in choices(v)
