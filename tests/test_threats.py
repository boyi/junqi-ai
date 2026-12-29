from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.agents.inference import probabilities
from junqi.models.contrast import worlds
from junqi.search import threats
from junqi.search.contrast import evaluate
from junqi.search.tree import Search, Simulation
from junqi.training.storage import records
from scripts import threat_pairs
from scripts.check_draws import choose
from scripts.pursuit_pairs import load
from scripts.safe_replay import invariant
from scripts.sampling_replay import observe

EXP = Path(__file__).parents[1] / "experiments"
CASES = Path(__file__).with_name("breadth_cases.jsonl")


def case(key):
    row = next(r for r in records(CASES) if r["case"] == key)
    return observe(row["view"]), list(map(tuple, row["moves"]))


def test_remote_capture_uses_defenders_coordinates_and_skips_contact():
    view = SimpleNamespace(
        board=[0] * 60, actions=[(7, 14), (9, 15)], history=[(1, 38, 33)]
    )
    view.board[15] = -13
    assert not threats.remote(view)
    view.board[14] = -13
    assert threats.remote(view)
    view.board[33] = -13
    view.actions.append((28, 33))
    assert not threats.remote(view)
    view.board[33] = 0
    assert threats.remote(view)


def test_ignore_noise_and_compare_worst_source_instead_of_pooled_gain():
    x = torch.zeros(2, 2, 16, 4)
    x[:, 0, :, 1] = 0.8
    x[:, 1, :, 1] = -0.1
    x[:, :, :, 2] = 0.04
    assert threats.select(x)[0] == 0
    x[1, :, :, 3] = 0.1
    idx, delta = threats.select(x)
    assert idx == 3
    assert torch.allclose(delta[:, 3], torch.full((2,), 0.05))
    assert threats.select(x.flip(1))[0] == idx
    common = torch.arange(16, dtype=torch.float32)[None, None, :, None]
    assert threats.select(x + common)[0] == idx


def test_sacrifices_require_all_alternatives_to_be_at_risk(monkeypatch):
    v, moves = case("rescue")
    assert threats.sacrifices(v, moves[0]) == moves
    other = next(m for m in v.actions if m not in moves)
    assert threats.sacrifices(v, other) == []
    mock = SimpleNamespace(
        guard=SimpleNamespace(hangs=set(moves)),
        check=lambda actions, depth, hold: set(actions) if hold else set(),
    )
    monkeypatch.setattr(threats, "Defence", lambda v: mock)
    assert threats.sacrifices(v, moves[0]) == []


def test_losing_third_layer_removes_a_sacrifice(monkeypatch):
    v, moves = case("rescue")

    def check(actions, depth, hold):
        if hold:
            return set(actions).intersection(moves)
        return {moves[-1]} if depth == 3 else set()

    mock = SimpleNamespace(guard=SimpleNamespace(hangs=set(moves)), check=check)
    monkeypatch.setattr(threats, "Defence", lambda v: mock)
    assert threats.sacrifices(v, moves[0]) == moves[:-1]
    assert not threats.sacrifices(v, moves[-1])


def test_incomplete_samples_never_decide(monkeypatch):
    v, moves = case("rescue")

    def fail(*args, **kwargs):
        raise ArithmeticError

    monkeypatch.setattr(threats, "worlds", fail)
    scores = [float(m == moves[0]) for m in v.actions]
    assert threats.reconsider(SimpleNamespace(search=None), v, scores) is scores


@pytest.fixture(scope="module")
def actors():
    files = [EXP / f"{name}.pt" for name in ("061", "068S", "069", "069F", "069D")]
    if not all(p.exists() for p in files):
        pytest.skip("requires 069 experiment")
    threat_pairs.setup(*files[:2], EXP)
    return threat_pairs.players


def test_wrong_parent_or_mode_cannot_activate_verification(actors):
    base, parent = (load(EXP / f"{name}.pt") for name in ("061", "068S"))
    for mode in ("remote", "full", "invalid", False, None):
        with pytest.raises(ValueError, match="reply verification"):
            Search(dict(base, threats069=mode))
    with pytest.raises(ValueError, match="defensive comparison"):
        Search(dict(parent, threats069="defence"))


def test_frozen_defender_sees_only_its_army_and_is_not_recursive(actors):
    v, moves = case("22")
    candidate = actors["remote"]
    teacher = threats.frozen(candidate)
    assert candidate.search.threats == "remote" and candidate.search.breadth
    assert teacher.search.threats is teacher.search.contrast is None
    _, b = next(worlds(candidate.search, v))
    s = Simulation(b, v.history)
    s.move(moves[1])
    u = s.decision()
    assert threats.remote(u)
    expected = probabilities(actors["base"], u)
    assert invariant(teacher, u, Random(69201)) == expected
    assert candidate.search.threats == "remote"


def test_remote_veto_and_full_veto_leave_the_correct_attack(actors):
    v, ms = case("22")
    assert choose(actors["guarded"], v) == ms[1]
    for name in ("remote", "full"):
        report = evaluate(actors[name], v, ms[0])
        assert not report["use"]
        assert report["gain"] > 0.39 and report["checks"][-1] < -0.38
    assert choose(actors["remote"], v) == ms[0]


def test_winning_delays_survive_a_small_positive_second_estimate(actors):
    v, ms = case("26")
    value = evaluate(actors["full"], v, ms[0])
    assert value["use"] and 0 < value["checks"][-1] < 0.04
    estimate, count = threats.confirm(actors["remote"], v, ms)
    assert count == 0 and estimate == pytest.approx(value["gain"])


def test_defence_preserves_guarantees_and_ignores_unknown_ranks(actors):
    v, moves = case("rescue")
    assert choose(actors["base"], v) == moves[0]
    assert threat_pairs.eligible("defence", v, moves[0])
    weights = invariant(actors["defence"], v, Random(69991))
    assert v.actions[weights.index(max(weights))] == moves[2]
    assert actors["base"].search.threats is None
