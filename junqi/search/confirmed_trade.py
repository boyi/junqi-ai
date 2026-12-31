"""Check a confirmed opportunity after a senior enemy has just taken a piece."""

from junqi.envs.game import reconstruct, rotate
from junqi.search import counter, recall
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices


def target(v, old):
    if v.board[old[1]] or not v.history:
        return
    away, _, j, result, rank, *_ = v.history[-1]
    if away and result == 1 and rank >= 7 and v.board[j] == -13:
        return j


def trade(v, old):
    """Only the side which has just lost a division or higher may intervene."""
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    j = target(v, old)
    if j is None:
        return
    bombs = [m for m in v.actions if m[1] == j and v.board[m[0]] == 10]
    if not bombs:
        return
    d = Defence(v)
    g = d.guard
    ranks = g.known[j]
    if g.forced or g.danger or not ranks.issubset({8, 9}):
        return
    if any(y == j and max(ranks) < v.board[x] < 10 for x, y in v.actions):
        return
    pool = choices(v, guard=g) - g.waste - g.losses
    for m in sorted(bombs):
        if m in pool and d.check([m], 3, True):
            return m


def decide(actor, v, state=counter.EMPTY):
    _, ref, _ = recall.decide(actor, v, state)
    if state == counter.EMPTY and ref.kind == "base":
        m = trade(v, ref.move)
        if m:
            return ref, counter.Turn(m, counter.EMPTY, "trade")
    return ref, ref


class TradePlayer(recall.RecallPlayer):
    def step(self, own, side, first, events, state=counter.EMPTY):
        v = reconstruct(own, side, first, events)
        _, q = decide(self.actor, v, state)
        return rotate(q.move, side), q.state
