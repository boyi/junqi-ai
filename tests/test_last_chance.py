"""The same private view must take the one possible flag under both HQ swaps."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest

from junqi.envs.game import reconstruct, rotate
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.last_chance import LastChancePlayer, only_chance
from junqi.search.rescue import Defence
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from scripts.recall_trial import verify


def args(side=0):
    data = json.loads(Path(__file__).with_name("last_chance_view.json").read_text())
    own = [0] * 30 + data["own"]
    events = data["events"]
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
    return own, side, events[0][0], events


def test_every_other_move_loses_and_both_headquarters_remain_possible():
    v = reconstruct(*args())
    hit = (6, 1)
    assert only_chance(v) == hit
    d = Defence(v)
    assert len(v.actions) == 31
    assert d.check(v.actions, 2, False) == set(v.actions) - {hit}
    assert not d.check(v.actions, 2, True)
    assert all(12 in d.guard.known[j] for j in (1, 3))
    verify(v, None, hit, policy=lambda u, _: only_chance(u))

    e = Evidence(v.history)
    sampler = Sampler(e, [[1.0] * 12 for _ in ORIGINS])
    b = opening(v)
    for i, x in sampler.draw(Random(107), fixed={e.at[1]: 12}).items():
        b[i] = -x
    for flag in (1, 3):
        s = Simulation(b, v.history)
        assert s.decision() == v
        s.move(only_chance(s.decision()))
        assert (s.prefix[-1][3] == 4) == (flag == 1)
        if flag == 1:
            assert s.game.is_terminal() and s.game.get_rewards()[0] == 1
        b[1], b[3] = b[3], b[1]


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("used", [False, True])
def test_last_chance_keeps_seat_state(side, used):
    class NoFallback:
        def step(self, *args):
            raise AssertionError("last chance was missed")

    player = LastChancePlayer(NoFallback())
    assert player.step(*args(side), used) == (rotate((6, 1), side), used)


def test_dont_gamble_when_proof_is_incomplete(monkeypatch):
    v = reconstruct(*args())
    check = Defence.check

    def incomplete(self, actions, depth, hold):
        return check(self, actions, depth, hold) - {(6, 11)}

    monkeypatch.setattr(Defence, "check", incomplete)
    assert only_chance(v) is None

    class Base:
        def step(self, *a):
            return (6, 11), False

    assert LastChancePlayer(Base()).step(*args()) == ((6, 11), False)


def test_reject_unmasked_board():
    v = reconstruct(*args())
    board = list(v.board)
    board[1] = -4
    with pytest.raises(ValueError, match="unmasked"):
        only_chance(replace(v, board=tuple(board)))
