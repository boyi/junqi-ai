"""A forced first move is followed by two separate masked continuations."""

import pytest

from junqi.envs.game import private_setup, reconstruct, rotate
from scripts import officer211, prefix211, response211


def test_private_alternating_prefix():
    _, _, b, f, h = next(officer211.pairs())
    v = reconstruct(private_setup(b, 0), 0, f, h)
    calls = []

    class Checked:
        def step(self, own, seat, first, events, plan):
            assert seat == 0 and len(events) == len(h) + len(calls) + 1
            assert all(len(e) == 6 for e in events)
            side = 1 - len(calls) % 2
            assert first == f ^ side
            half = private_setup(b, side)
            assert own == (half[::-1] if side else half)
            assert plan is (calls[-2] if len(calls) >= 2 else None)
            calls.append(object())
            return reconstruct(own, seat, first, events).actions[0], calls[-1]

    ref = prefix211.Simulation(b, v.history)
    ref.move((36, 31))
    sims = list(prefix211.branches(b, v, ref.prefix[0], Checked()))
    assert len(calls) == max(prefix211.DEPTHS)
    for depth, sim in zip(prefix211.DEPTHS, sims, strict=True):
        assert sim.prefix == sims[-1].prefix[: 1 + depth]
        if depth:
            assert sim.prefix[1][1:3] == rotate(ref.decision().actions[0], 1)


def test_abort_on_different_first_result():
    _, _, b, f, h = next(officer211.pairs())
    v = reconstruct(private_setup(b, 0), 0, f, h)
    with pytest.raises(ValueError, match="combat"):
        next(prefix211.branches(b, v, (0, 36, 31, 4, -1, -1), None))


def test_immediate_removal_needs_a_surviving_attacker():
    win = (0, 36, 35, 1, -1, -1)
    assert not response211.removed([win])
    assert response211.removed([win, (1, 45, 35, 1, -1, -1)])
    assert response211.removed([win, (1, 45, 35, 3, -1, -1)])
    assert not response211.removed([win, (1, 45, 35, 2, -1, -1)])
    assert not response211.removed([win, (1, 45, 40, 1, -1, -1)])
    with pytest.raises(ValueError, match="win"):
        response211.removed([(0, 36, 35, 3, -1, -1)])


def test_recovered_plans_follow_the_player_not_the_move_number():
    _, _, b, f, h = next(officer211.pairs())
    v = reconstruct(private_setup(b, 0), 0, f, h)
    seq = [*h, [0, 36, 31, 0, -1, -1]]

    class Separate:
        def step(self, own, side, first, events, plan):
            t = len(events)
            assert side == seq[t][0] and first == f
            assert own == private_setup(b, side)
            assert events == seq[:t]
            assert plan == (None if t < 2 else [side, t - 2])
            return seq[t][1:3], [side, t]

    alt = [0, 36, 32, 0, -1, -1]
    before, after = prefix211.recover(b, f, seq, v, alt, Separate())
    assert before == ([1, 37], [0, 38])
    assert after[0] == before[0] and after[0] is not before[0]
    assert after[1].base == before[1] and after[1].move == (36, 32)
    assert after[1].root == v and after[1].depth == 2
    with pytest.raises(ValueError, match="reference move"):
        prefix211.recover(b, f, [*h, alt], v, alt, Separate())
