"""Compare same-intruder replies across every supported identity of an offer."""

from typing import NamedTuple

from junqi._engine import moves
from junqi.envs.game import reconstruct, rotate
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.response import ResponsePlayer, decide, select
from junqi.search.sampling import supported

MODES = ("rank", "covered", "strict")


class Capture(NamedTuple):
    rank: int
    victim: int
    # Strongest surviving recapturer. Zero when only trades or losses exist.
    cover: int


class Comparison(NamedTuple):
    before: tuple[Capture, ...]
    after: tuple[Capture, ...]

    def added(self):
        existing = {(c.rank, c.victim) for c in self.before}
        return tuple(c for c in self.after if (c.rank, c.victim) not in existing)

    def allow(self, mode):
        if mode == "rank":
            return {c.rank for c in self.after} <= {c.rank for c in self.before}
        if mode == "covered":
            return all(c.cover for c in self.added())
        if mode == "strict":
            return not self.added()
        raise ValueError("unknown counterplay mode")


def _captures(v, attack, ranks):
    i, j = attack
    # Only the offered piece moves. Other hidden ranks affect occupancy alone.
    board = [-2 if x == -13 else x for x in v.board]
    board[i] = 0
    out = []
    for rank in sorted(ranks):
        if combat(v.board[i], rank) != 2:
            continue
        board[j] = -rank
        for src, dst in moves(board, 1):
            victim = board[dst]
            if src != j or victim <= 0 or combat(rank, victim) != 1:
                continue
            reply = after(board, j, dst)
            cover = max(
                (
                    reply[a]
                    for a, b in moves(reply, 0)
                    if b == dst and combat(reply[a], rank) == 1
                ),
                default=0,
            )
            out.append(Capture(rank, dst, cover))
    return tuple(sorted(out))


def compare(v, old, alt):
    """Both attacks must be legal on the very same moved unknown."""
    check(v)
    i, j = old
    if (
        old not in v.actions
        or alt not in v.actions
        or j != alt[1]
        or v.board[j] != -13
        or not v.moved[j]
        or not 2 <= v.board[alt[0]] < v.board[i] <= 9
    ):
        raise ValueError("expected two attacks on the same moved unknown")
    ranks = supported(Evidence(v.history))[j]
    return Comparison(_captures(v, old, ranks), _captures(v, alt, ranks))


def screen(v, pair):
    """Keep the default 106 loss veto and its one-opportunity budget."""
    old, q = pair
    if select(v, old, q) == old:
        return None
    return compare(v, old, q.move)


class CounterplayPlayer(ResponsePlayer):
    """Keep the returned used flag per game and seat; start each one at False."""

    def __init__(self, base, ranking, weights, *, mode="strict"):
        if mode not in MODES:
            raise ValueError("unknown counterplay mode")
        super().__init__(base, ranking, weights)
        self.mode = mode

    def step(self, own, side, first, events, used=False):
        v = reconstruct(own, side, first, events)
        old, q = decide(self.actor, self.rankers, self.nets, v, used)
        routes = screen(v, (old, q))
        action = q.move if routes is not None and routes.allow(self.mode) else old
        return rotate(action, side), used or q is not None
