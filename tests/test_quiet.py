"""Quiet clock, rank substitutions and actual private decisions in 081–094 #1049."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from junqi.envs.game import reconstruct
from junqi.search import quiet
from scripts.recall_trial import verify


def case(t):
    r = json.loads(Path(__file__).with_name("quiet_view.json").read_text())
    assert set(r) == {"own", "events", "later"}
    return reconstruct([0] * 30 + r["own"], 0, 1, (r["events"] + r["later"])[: t - 1])


@pytest.mark.parametrize(
    ("ply", "draws"),
    [
        (114, {(17, 18)}),
        (142, {(17, 11), (17, 12), (17, 13)}),
        (144, {(11, 12), (11, 16), (11, 17)}),
        (146, set()),
    ],
)
def test_compatible_ranks_and_rotated_seats(ply, draws):
    v = case(ply)
    expected = {m: 0 if m in draws else -1 for m in v.actions}
    assert quiet.scores(v) == expected
    verify(v, None, expected, policy=lambda u, _: quiet.scores(u))


def test_deadline_in_cache_and_old_move_if_tied():
    v = case(144)
    m = (11, 7)
    assert quiet.scores(v)[m] == -1
    assert quiet.improve(None, replace(v, quiet=69), m) == m
    assert quiet.scores(replace(v, quiet=69))[m] == 0
    assert quiet.scores(v)[m] == -1
    assert quiet.improve(None, v, (11, 16)) == (11, 16)


def test_invalid_observation_and_unsupported_position():
    v = case(144)
    assert quiet.scores(case(2)) is None
    assert quiet.scores(replace(v, actions=v.actions + ((59, 58),))) is None
    with pytest.raises(ValueError, match="invalid quiet"):
        quiet.scores(replace(v, quiet=70))
    with pytest.raises(ValueError, match="invalid proposal"):
        quiet.improve(None, v, (1, 2))
    revealed = list(v.board)
    revealed[49] = -6
    with pytest.raises(ValueError, match="unmasked"):
        quiet.scores(replace(v, board=tuple(revealed)))


def test_reject_disagreement_even_on_a_future_node(monkeypatch):
    v = case(144)
    real = quiet.transitions

    def changed(board, side):
        edges = real(board, side)
        if side and board[49] == -7:
            edges.popitem()
        return edges

    quiet.table.cache_clear()
    monkeypatch.setattr(quiet, "transitions", changed)
    assert quiet.scores(v) is None
    quiet.table.cache_clear()


def test_112c_keeps_the_only_draw_and_overrides_later_error():
    path = Path("experiments/061.pt")
    if not path.is_file():
        pytest.skip("requires frozen 061")
    p = quiet.QuietPlayer(path)
    r = json.loads(Path(__file__).with_name("quiet_view.json").read_text())
    own = [0] * 30 + r["own"]
    assert p.step(own, 0, 1, r["events"][:113]) == ((17, 18), None)
    m, plan = p.step(own, 0, 1, r["events"])
    assert m == (17, 11)
    assert p.step(own, 0, 1, r["events"] + r["later"][:2], plan) == ((11, 12), None)
