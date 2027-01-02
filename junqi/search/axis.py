"""Play a complete game in one private coordinate system, including search plans."""

from dataclasses import dataclass

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.search.reflection import action, flip, reflected


def right(half, first):
    return half[26] == 12


def left(half, first):
    return half[28] == 12


def native(half, first):
    return False


def opposite(half, first):
    return True


@dataclass(frozen=True)
class Plan:
    setup: tuple
    first: int
    prefix: tuple
    move: tuple
    inner: object


def prepare(own, seat, first, h, select):
    if seat not in (0, 1) or first not in (0, 1) or len(own) != 60:
        raise ValueError("invalid setup")
    setup = tuple(own[::-1] if seat else own)
    if any(setup[:30]) or not all(0 <= r <= 12 for r in setup[30:]):
        raise ValueError("expected private ranks only")
    if setup.count(12) != 1 or setup.index(12) not in (56, 58):
        raise ValueError("missing flag at headquarters")
    starts = first ^ seat
    if len(h) % 2 != starts:
        raise ValueError("not our turn")
    turn = select(setup[30:], starts)
    events = [reverse(e) if seat else tuple(e) for e in h]
    if turn:
        setup = flip(setup)
        events = reflected(events)
    return turn, setup, starts, tuple(map(tuple, events))


class Player:
    """The selector sees only our initial half and who goes first."""

    def __init__(self, base, select=right):
        self.base, self.select = base, select

    def step(self, own, seat, first, h, pending=None):
        turn, setup, starts, events = prepare(own, seat, first, h, self.select)
        state = None
        if pending is not None:
            if (
                not isinstance(pending, Plan)
                or pending.setup != setup
                or pending.first != starts
                or len(events) != len(pending.prefix) + 2
                or events[:-2] != pending.prefix
                or events[-2][:3] != (0, *pending.move)
                or events[-1][0] != 1
            ):
                raise ValueError("unrelated orientation plan")
            state = pending.inner
        move, post = self.base.step(setup, 0, starts, events, state)
        m = rotate(action(move) if turn else move, seat)
        if rotate(m, seat) not in reconstruct(own, seat, first, h).actions:
            raise ValueError("illegal transformed action")
        return m, Plan(setup, starts, events, tuple(move), post)
