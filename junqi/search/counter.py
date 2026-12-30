"""095. Test a direct rush against an exposed flag and plan an interception.

The enemy rank is a hypothesis from a masked view. The opponent can always
deviate. Continuations are conditional on actually seeing the expected events.
"""

from typing import NamedTuple

from junqi._engine import moves, rail_breach, rail_hold
from junqi.envs.game import reconstruct, rotate
from junqi.search.evidence import combat
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.siege import SiegePlayer, propose


class Reply(NamedTuple):
    ours: tuple[int, int, int]
    theirs: tuple[int, int, int]
    move: tuple[int, int]


class State(NamedTuple):
    remaining: int = 0
    replies: tuple[Reply, ...] = ()


class Turn(NamedTuple):
    move: tuple[int, int]
    state: State
    kind: str
    rank: int = 0


def route(x, flag):
    """Side railway down to the corner, then the revealed headquarters."""
    col = 0 if flag == 56 else 4
    row, j = divmod(x, 5)
    if row >= 10 or row == 0 or (j != col and row not in (1, 5, 6)):
        return ()
    edge = 5 * row + col
    step = 1 if j < col else -1
    return (*range(x, edge, step), *range(edge, 56 + col, 5), flag)


def window(v, old):
    if not v.history or 9 in v.board or v.quiet >= 65 or v.board[old[1]]:
        return ()
    p, _, x, result, *_ = v.history[-1]
    if p != 1 or result not in (0, 1) or v.board[x] != -13 or not v.moved[x]:
        return ()
    path = route(x, v.board.index(12))
    if not path or any(v.board[i] < 0 or v.board[i] in (10, 11) for i in path[1:]):
        return ()
    return path


def advance(board, path):
    """Same progress rule as the conditional search, without engineer shortcuts."""
    x = path[0]
    b = list(board)
    b[x] = -2
    legal = set(moves(b, 1))
    for j in range(len(path) - 1, 0, -1):
        if (x, path[j]) in legal:
            return path[j:]
    return ()


def intercept(board, path, rank, m, replies=2):
    """One plan for all supported ranks on this route, up to two replies.

    A lower rank surviving the same contacts yields the same public moves.
    A lower rank or bomb removed earlier needs no further interception.
    Other enemy pieces may not be probed in this local continuation.
    """
    i, j = m
    x = path[0]
    b = list(board)
    value = b[i]
    b[i] = 0
    if b[j]:
        if j != x:
            return None
        if combat(value, rank) != 2:
            return ()
        outcome = 2
    else:
        b[j] = value
        outcome = 0
    path = advance(b, path)
    if not path or len(path) == 1:
        return None
    y = path[0]
    hit = int(bool(b[y]))
    if hit and combat(rank, b[y]) != 1:
        return ()
    if not replies:
        return None
    b[x], b[y] = 0, -13
    actions = moves(b, 0)
    # Capture a surviving attacker outright before considering another block.
    for a in sorted(actions, key=lambda a: (b[a[0]], a)):
        if a[1] == y and combat(b[a[0]], rank) != 2:
            return (Reply((i, j, outcome), (x, y, hit), a),)
    if replies > 1:
        for a in sorted(actions, key=lambda a: (a[1] not in path, b[a[0]], a)):
            if b[a[1]]:
                continue
            tail = intercept(b, path, rank, a, replies - 1)
            if tail is not None:
                return (Reply((i, j, outcome), (x, y, hit), a), *tail)
    return None


def adjust(v, d, r):
    """An advance on the same track can stop short of the expected square."""
    x, y, k = v.history[-1][1:4]
    if x != r.theirs[0] or k not in (0, 1):
        return
    path = route(x, v.board.index(12))
    if r.theirs[1] not in path or y not in path[1 : path.index(r.theirs[1])]:
        return
    path = path[path.index(y) :]
    rank = max(d.guard.known[y] - {10}, default=0)
    if not 2 <= rank <= 9:
        return
    # Rebuild the continuation. A previously planned capture might no longer
    # be legal, and a new staging square may now be available.
    for a in sorted(
        v.actions,
        key=lambda m: (m[1] != y, m != r.move, m[1] not in path, v.board[m[0]], m),
    ):
        if v.board[a[1]] and a[1] != y:
            continue
        plan = intercept(v.board, path, rank, a)
        if plan is not None and rail_hold(v.board, d.masks, v.quiet, a):
            return Turn(a, State(replies=plan), "adjust", rank)


def response(v, state):
    if not state.replies or len(v.history) < 2:
        return
    r = state.replies[0]
    if v.history[-2][1:4] != r.ours:
        return
    d = Defence(v)
    if d.guard.forced or d.guard.danger:
        return
    if v.history[-1][1:4] != r.theirs:
        return adjust(v, d, r)
    if r.move in v.actions and rail_hold(v.board, d.masks, v.quiet, r.move):
        return Turn(r.move, State(replies=state.replies[1:]), "follow")


def start(v, old, *, broad=False):
    check(v)
    path = window(v, old)
    if not path:
        return
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger:
        return
    rank = max(g.known[path[0]] - {10}, default=0)
    if rank < 6 or rank > 9:
        return
    if any(v.board[i] >= rank for i in path[1:-1]):
        return
    pool = choices(v, guard=g)
    if old not in pool:
        return
    # A probe gets immediate feedback. With a quiet redeployment, protect
    # against overreacting to one high rank among many plausible low ranks.
    ranks = g.known[path[0]]
    speculative = not broad and (min(ranks) < 6 or 10 in ranks)
    candidates = [
        m
        for m in pool
        if m != old
        and (
            m[1] == path[0] or (not speculative and not v.board[m[1]] and m[1] in path)
        )
    ]
    if not candidates:
        return
    candidates.sort(key=lambda m: (m[1] != path[0], v.board[m[0]], m))
    for m in candidates:
        plan = intercept(v.board, path, rank, m)
        if plan is None or not rail_hold(v.board, d.masks, v.quiet, m):
            continue
        hypotheses = (
            (rank,) if broad or m[1] == path[0] else sorted(ranks, reverse=True)
        )
        if not all(
            rail_breach(v.board, d.masks, v.quiet, old, path, r, 1_000_000)
            for r in hypotheses
        ):
            return
        return Turn(m, State(replies=plan), "start", rank)


EMPTY = State()


def decide(actor, v, state=EMPTY, *, broad=False):
    check(v)
    old, q = propose(actor, v, state.remaining)
    if not q.depth:
        change = response(v, state) or start(v, q.move, broad=broad)
        if change:
            return old, change
    return old, Turn(q.move, State(q.remaining), "siege" if q.depth else "base")


class CounterPlayer(SiegePlayer):
    def step(self, own, side, first, events, state=EMPTY):
        v = reconstruct(own, side, first, events)
        _, q = decide(self.actor, v, state)
        return rotate(q.move, side), q.state
