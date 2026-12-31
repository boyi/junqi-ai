"""Cases found by comparing both terminal-return training variants with 119."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi import challenge119
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.assault import restore
from scripts import assault_games as games
from scripts import assault_search

CASES = json.loads(Path(__file__).with_name("assault_search_views.json").read_text())
JOINT = Path("configs/assault123.json")
DIRECT = Path("configs/assault123-direct.json")


def view(n):
    own, first, events, old, other = CASES[n]
    assert len(own) == 30 and min(own) >= 0
    v = reconstruct([0] * 30 + own, 0, first, events)
    u = reconstruct(
        own[::-1] + [0] * 30, 1, first ^ 1, [challenge119.reverse(e) for e in events]
    )
    assert u == v
    assert tuple(old) in v.actions and tuple(other) in v.actions
    return v, tuple(old), tuple(other)


def test_moved_nonmine_cannot_become_a_deferral():
    v, old, _ = view(0)
    assert old == (9, 8) and v.moved[8] and v.history[-1][1:3] == (13, 8)
    assert assault_search.proposal(None, None, v, old, object()) is None


def test_disagreement_only_vetoes_the_override(monkeypatch):
    v, old, new = view(1)
    assert not v.moved[old[1]]
    p = SimpleNamespace(actor=None, nets=None)
    monkeypatch.setattr(
        assault_search,
        "neural_prior",
        lambda actor, w: [float(m == old) for m in w.actions],
    )

    def choose(w, prior, nets, model):
        return w.actions.index(model), True

    monkeypatch.setattr(assault_search, "choose", choose)
    assert assault_search.proposal(p, new, v, old, None) == new
    assert assault_search.proposal(p, new, v, old, old) is None
    assert assault_search.proposal(p, new, v, old, new) == new


@pytest.fixture(scope="module")
def trial():
    if not all((challenge119.ROOT / key).is_file() for key in challenge119.FILES):
        pytest.skip("local 119 assets required")
    torch.set_num_threads(1)
    base = challenge119.load()[1].player
    return assault_search.Trial(
        base,
        restore(json.loads(JOINT.read_text())),
        restore(json.loads(DIRECT.read_text())),
    )


@pytest.mark.parametrize(
    "index,override", [(0, False), (1, False), (2, False), (3, True)]
)
def test_exact_searched_prefix_and_rotated_case(trial, index, override):
    v, old, new = view(index)
    assert assault_search.proposal(trial.base, trial.net, v, old, None) == new
    expected = new if override else old
    half, first, line, *_ = CASES[index]
    for side in (0, 1):
        own = [0] * 30 + half
        events = [challenge119.reverse(e) for e in line] if side else line
        args = own[::-1] if side else own, side, first ^ side, events
        assert trial.base.step(*args, None) == (rotate(old, side), None)
        action, state = trial.step(*args, None)
        assert action == rotate(expected, side)
        assert isinstance(state, assault_search.Used) == override


def test_search_preserves_plans_and_limits_intervention(monkeypatch):
    state = object()
    moves = []

    def step(own, side, first, events, pending):
        moves.append(pending)
        return (9, 8), pending

    trial = assault_search.Trial(SimpleNamespace(step=step, actor=None), None, None)
    monkeypatch.setattr(assault_search, "proposal", lambda *args: (19, 8))
    b = next(games.blocks("dev", 32, 45))[0][2]
    args = private_setup(b, 0), 0, 0, []
    assert trial.step(*args, state) == ((9, 8), state)
    m, used = trial.step(*args)
    assert m == (19, 8)
    assert trial.step(*args, used) == ((9, 8), used)
    assert moves == [state, None, None]


def test_corrupt_strong_control_rejected():
    b = next(games.blocks("dev", 32, 45))[0][2]
    row = {"board": b, "first": 0, "events": [], "score": 0}
    with pytest.raises(ValueError, match="control result"):
        assault_search.scan(row, None)
