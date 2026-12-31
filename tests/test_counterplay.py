"""Masked fixtures from historical synthetic seats. No opposing setup."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from junqi.envs.game import reconstruct, rotate
from junqi.search import counterplay
from junqi.search.counterplay import Capture, Comparison, compare
from junqi.search.response import Challenge
from scripts.counterplay_check import check_all

VIEWS = json.loads(Path(__file__).with_name("counterplay_views.json").read_text())


def case(name):
    g = VIEWS[name]
    ev = g["events"]
    return (
        reconstruct([0] * 30 + g["own"], 0, ev[0][0], ev),
        tuple(g["old"]),
        tuple(g["alt"]),
    )


@pytest.mark.parametrize("name", list(VIEWS))
def test_every_supported_identity_matches_engine(name):
    v, a, b = case(name)
    result = check_all(v, a, b)
    assert result["identities"] and result["replies"]


def test_vacating_rail_opens_second_capture():
    v, a, b = case("18")
    replies = compare(v, a, b)
    assert a == (36, 35) and b == (40, 35)
    # A division on H1 cannot pass I1 until the platoon attacks.
    assert Capture(7, 45, 0) in replies.added()
    assert not replies.allow("strict")


def test_retake_must_survive_against_this_identity():
    replies = compare(*case("340"))
    assert replies.added() == (
        Capture(7, 49, 9),
        Capture(8, 49, 9),
        Capture(9, 49, 0),
    )
    assert not replies.allow("covered")
    assert Comparison((), replies.after[:2]).allow("covered")


def test_same_rank_different_victim():
    replies = compare(*case("1955"))
    assert replies.allow("rank") and not replies.allow("strict")
    assert replies.added() == (Capture(8, 43, 0),)
    assert compare(*case("98")).allow("strict")
    with pytest.raises(ValueError, match="unknown"):
        replies.allow("unsafe")


def test_reject_invalid_inputs():
    v, a, b = case("443")
    board = list(v.board)
    board[a[1]] = -7
    with pytest.raises(ValueError, match="unmasked"):
        compare(replace(v, board=tuple(board)), a, b)
    for m in (a, (b[0], b[0])):
        with pytest.raises(ValueError, match="same moved"):
            compare(v, a, m)


@pytest.mark.parametrize("name,accept", [("18", False), ("98", True)])
@pytest.mark.parametrize("side", [0, 1])
def test_preserve_chance_and_original_veto(monkeypatch, name, accept, side):
    v, old, alt = case(name)
    g = VIEWS[name]
    events, own = g["events"], [0] * 30 + g["own"]
    if side:
        own.reverse()
        events = [
            [
                1 - p,
                *rotate((i, j), 1),
                k,
                59 - y if y >= 0 else -1,
                59 - x if x >= 0 else -1,
            ]
            for p, i, j, k, x, y in events
        ]
    args = (own, side, events[0][0], events)
    q = Challenge(alt, True, ((True,) * 3,) * 2, (0.0,) * 2, (0.0,) * 2)
    assert counterplay.screen(v, (old, q._replace(safe=False))) is None

    def fixed(actor, rankers, nets, u, used):
        assert v == u
        return old, None if used else q

    def setup(self, *args):
        self.actor = self.rankers = self.nets = None

    monkeypatch.setattr(counterplay, "decide", fixed)
    monkeypatch.setattr(counterplay.ResponsePlayer, "__init__", setup)
    p = counterplay.CounterplayPlayer(None, None, None)
    assert p.step(*args) == (rotate(alt if accept else old, side), True)
    assert p.step(*args, True) == (rotate(old, side), True)
    with pytest.raises(ValueError):
        counterplay.CounterplayPlayer(None, None, None, mode="bad")
