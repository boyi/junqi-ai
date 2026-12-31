"""New batch, game 99. Only our initial army and the 60 public moves before B4."""

from dataclasses import replace
from random import Random

import pytest

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from scripts import terminal_finish as finish

HOME = [0] * 30 + [
    5,
    1,
    9,
    1,
    7,
    10,
    0,
    5,
    0,
    10,
    4,
    6,
    0,
    2,
    8,
    3,
    0,
    3,
    0,
    7,
    11,
    11,
    1,
    2,
    4,
    3,
    12,
    11,
    6,
    2,
]
PUBLIC = [
    [0, 34, 29, 1, -1, -1],
    [1, 18, 23, 0, -1, -1],
    [0, 29, 24, 1, -1, -1],
    [1, 23, 24, 1, -1, -1],
    [0, 32, 27, 1, -1, -1],
    [1, 22, 27, 3, 56, -1],
    [0, 39, 24, 3, -1, 3],
    [1, 16, 21, 0, -1, -1],
    [0, 44, 19, 1, -1, -1],
    [1, 14, 13, 0, -1, -1],
    [0, 19, 9, 1, -1, -1],
    [1, 21, 27, 0, -1, -1],
    [0, 49, 19, 0, -1, -1],
    [1, 27, 32, 0, -1, -1],
    [0, 19, 14, 0, -1, -1],
    [1, 32, 33, 1, -1, -1],
    [0, 30, 25, 1, -1, -1],
    [1, 20, 25, 3, -1, -1],
    [0, 35, 20, 0, -1, -1],
    [1, 33, 31, 1, -1, -1],
    [0, 20, 21, 0, -1, -1],
    [1, 15, 40, 1, -1, -1],
    [0, 41, 46, 0, -1, -1],
    [1, 40, 45, 1, -1, -1],
    [0, 54, 29, 0, -1, -1],
    [1, 45, 50, 2, -1, -1],
    [0, 29, 28, 1, -1, -1],
    [1, 26, 35, 0, -1, -1],
    [0, 21, 17, 0, -1, -1],
    [1, 35, 50, 1, -1, -1],
    [0, 14, 19, 0, -1, -1],
    [1, 50, 55, 2, -1, -1],
    [0, 28, 23, 0, -1, -1],
    [1, 10, 50, 0, -1, -1],
    [0, 46, 50, 1, -1, -1],
    [1, 5, 50, 2, -1, -1],
    [0, 19, 14, 0, -1, -1],
    [1, 31, 36, 0, -1, -1],
    [0, 50, 10, 0, -1, -1],
    [1, 36, 42, 0, -1, -1],
    [0, 10, 11, 0, -1, -1],
    [1, 42, 43, 1, -1, -1],
    [0, 37, 32, 0, -1, -1],
    [1, 43, 48, 0, -1, -1],
    [0, 11, 7, 1, -1, -1],
    [1, 48, 47, 1, -1, -1],
    [0, 52, 46, 0, -1, -1],
    [1, 13, 14, 2, -1, -1],
    [0, 17, 13, 0, -1, -1],
    [1, 12, 7, 1, -1, -1],
    [0, 13, 8, 3, -1, -1],
    [1, 7, 13, 0, -1, -1],
    [0, 9, 7, 0, -1, -1],
    [1, 47, 52, 0, -1, -1],
    [0, 7, 6, 1, -1, -1],
    [1, 13, 7, 0, -1, -1],
    [0, 14, 13, 0, -1, -1],
    [1, 52, 51, 2, -1, -1],
    [0, 6, 7, 1, -1, -1],
    [1, 0, 5, 0, -1, -1],
]

OLD = (7, 8)
BLOCK = (13, 8)
CAPTURE = (8, 3)


class Original:
    actor = None

    def step(self, own, side, first, events, state):
        assert len(events) == 60
        return rotate(OLD, side), None


def test_certain_win_keeps_the_rail_blocked_and_preserves_immediate_wins():
    v = reconstruct(HOME, 0, 0, PUBLIC)
    g = Guard(v, Evidence(v.history))
    assert not g.mates and g.known[3] == {12}
    assert finish.finish(v, OLD) == (BLOCK, finish.TakeFlag(CAPTURE))
    assert finish.finish(v, BLOCK) is None
    assert finish.finish(replace(v, quiet=68), OLD) is None
    with pytest.raises(ValueError, match="disappeared"):
        finish.Trial(Original()).step(HOME, 0, 0, PUBLIC, finish.TakeFlag(CAPTURE))


@pytest.mark.parametrize("rank", [1, 8, 10])
def test_all_legal_replies_in_compatible_engineer_general_and_bomb_examples(rank):
    v = reconstruct(HOME, 0, 0, PUBLIC)
    e = Evidence(v.history, stable_sampling=True)
    b = opening(v)
    for t, r in (
        Sampler(e, [[1] * 12] * 25).draw(Random(13099), fixed={e.at[5]: rank}).items()
    ):
        b[t] = -r

    # Vacating B3 lets a general or a bomb remove our general on the B-file rail.
    sim = Simulation(b, v.history)
    assert sim.decision() == v
    sim.move(OLD)
    sim.move(rotate((5, 8), 1))
    assert (sim.prefix[-1][3] == 3) == (rank in (8, 10))
    if rank in (8, 10):
        assert CAPTURE not in sim.decision().actions

    sim = Simulation(b, v.history)
    sim.move(BLOCK)
    replies = sim.decision().actions
    assert replies
    for reply in replies:
        line = Simulation(b, v.history)
        line.move(BLOCK)
        line.move(reply)
        assert not line.game.is_terminal()
        assert finish.finish(line.decision(), CAPTURE) is None
        h = PUBLIC + list(line.prefix)
        for seat in (0, 1):
            player = finish.Trial(Original())
            own = HOME[::-1] if seat else HOME
            log = list(map(reverse, h)) if seat else h
            m, state = player.step(own, seat, seat, log[:-2])
            assert rotate(m, seat) == BLOCK
            take, post = player.step(own, seat, seat, log, state)
            assert rotate(take, seat) == CAPTURE and post is None
        line.move(CAPTURE)
        assert line.game.is_terminal() and line.game.get_rewards()[0] == 1
