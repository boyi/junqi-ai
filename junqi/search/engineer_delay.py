"""Exploratory veto for a known engineer approaching the mine in front of our flag."""

from junqi._engine import moves
from junqi.search import retaliate203
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import supported


def route(v, option):
    """One or two unobstructed enemy moves. No claim that the raid is forced."""
    check(v)
    gate = v.board.index(12) - 5
    src = option.attack[1]
    if v.board[gate] != 11 or supported(Evidence(v.history))[src] != {1}:
        return
    board = list(v.board)
    i, j = option.quiet
    board[i], board[j] = 0, board[i]
    board[src] = -1
    first = sorted(y for x, y in moves(board, 1) if x == src)
    if gate in first:
        return src, gate
    for y in first:
        if board[y]:
            continue
        after = board.copy()
        after[src], after[y] = 0, -1
        if (y, gate) in moves(after, 1):
            return src, y, gate


class Player(retaliate203.Player):
    """The veto still consumes the one trial. Do not change a later attack."""

    def __init__(self, base, model):
        self.model = model
        super().__init__(base, self.delay)

    def delay(self, option):
        return self.model.delay(option) and route(self.trial.v, option) is None
