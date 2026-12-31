"""Offline follow-up to 121. Preserve a camp route after a mine is cleared."""

from dataclasses import dataclass

from junqi._engine import moves

from junqi.envs.game import CAMPS, Memory, private_setup, reconstruct, rotate
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, after, entrances


def route(board, source, target, side, limit):
    """Single-piece route via empty cells. Keep bomb transfers inside camps.

    No intermediate captures or other pieces moving. Recompute after each reply.
    The opponent is a hypothetical commander, never a referee observation.
    """
    start = list(board)
    if side:
        start[source] = -9
    queue = [(start, source, ())]
    seen = {source}
    for b, pos, path in queue:
        if len(path) >= limit:
            continue
        for i, j in moves(b, side):
            if i != pos:
                continue
            if j == target:
                return path + ((i, j),)
            if j not in seen and not b[j] and (side or j in CAMPS):
                seen.add(j)
                queue.append((after(b, i, j), j, path + ((i, j),)))
    return ()


def bomb_path(board, gate, limit):
    b = list(board)
    b[gate] = -9
    options = (route(b, i, gate, 0, limit) for i, r in enumerate(b) if r == 10)
    return min(filter(bool, options), key=lambda line: (len(line), line), default=())


@dataclass(frozen=True)
class Watch:
    gate: int
    attacker: int
    steps: int


def contested(board, attacker, reserve):
    """Can this invader occupy a transit camp, take the bomb or hit the gate early?

    Explore every route of this one hypothetical commander, including captures
    of lower ranks. The defender moves second. The final exchange is not a
    transfer, so only the preceding camp moves need protection.
    """
    start = list(board)
    start[attacker] = -9
    gate = reserve[-1][1]
    frontier = [(start, attacker)]
    for src, dst in reserve[:-1]:
        following = []
        for b, x in frontier:
            for i, j in moves(b, 1):
                if i != x:
                    continue
                if j in (src, dst, gate):
                    return True
                if 0 <= b[j] < 9:
                    following.append((after(after(b, i, j), src, dst), j))
        frontier = following
    return False


def rescue(v, *, allow_contested=False):
    """Choose a surviving recapture that leaves time to cover the exposed flag."""
    if not v.history or 10 not in v.board or 12 not in v.board:
        return None
    p, _, gate, outcome, lost, *_ = v.history[-1]
    if (p, outcome, lost) != (1, 1, 11) or not any(h[5] >= 0 for h in v.history):
        return None
    gates = entrances(v.board.index(12))
    if gate not in gates or any(v.board[j] != 11 for j in gates - {gate}):
        return None
    guard = Guard(v, Evidence(v.history))
    if guard.wins or guard.known[gate] != {1}:
        return None
    # A single observed invader has already won an exchange in our half.
    invaders = [
        i
        for i, ranks in guard.known.items()
        if i >= 30 and 9 in ranks and min(ranks) > 1
    ]
    if len(invaders) != 1:
        return None
    x = invaders[0]
    choices = []
    for i, j in sorted(guard.saves & guard.allowed):
        if j != gate or not 2 <= v.board[i] < 9:
            continue
        b = after(list(v.board), i, j)
        chase = route(b, x, j, 1, 3)
        if len(chase) < 2:
            continue
        reserve = bomb_path(b, j, len(chase))
        if reserve:
            choices.append(
                (
                    (len(reserve) - len(chase), v.board[i], i),
                    (i, j),
                    Watch(j, x, len(chase)),
                    reserve,
                )
            )
    if choices:
        _, move, watch, path = min(choices, key=lambda row: row[0])
        if not allow_contested and contested(after(list(v.board), *move), x, path):
            return None
        return move, watch


def continue_watch(v, watch):
    """Cancel on a changed threat, a race to the flag or a blocked route."""
    p, i, j, outcome, *_ = v.history[-1]
    if (p, i, outcome) != (1, watch.attacker, 0) or v.quiet >= 68:
        return None
    guard = Guard(v, Evidence(v.history))
    if guard.danger or guard.forced or guard.probes or 9 not in guard.known[j]:
        return None
    chase = route(v.board, j, watch.gate, 1, watch.steps - 1)
    if not chase:
        return None
    # We move now and can still recapture immediately after their arrival.
    reserve = bomb_path(v.board, watch.gate, len(chase) + 1)
    if len(reserve) < 2 or reserve[0] not in guard.allowed:
        return None
    return reserve[0], Watch(watch.gate, j, len(chase)) if len(reserve) > 2 else None


class Trial:
    """Per-game pending state. Defer the actual exchange to the original policy."""

    def __init__(self, base, *, allow_contested=False):
        self.allow_contested = allow_contested
        self.base = base
        self.actor = base.actor

    def step(self, own, side, first, events, pending):
        if isinstance(pending, Watch):
            proposed = continue_watch(reconstruct(own, side, first, events), pending)
            if proposed:
                return rotate(proposed[0], side), proposed[1]
            pending = None
        if events and events[-1][3] == 1:
            proposed = rescue(
                reconstruct(own, side, first, events),
                allow_contested=self.allow_contested,
            )
            if proposed:
                return rotate(proposed[0], side), proposed[1]
        return self.base.step(own, side, first, events, pending)


def openings(board, first, line, *, allow_contested=False):
    """Find possible triggers using the owner's memory. No continuation labels."""
    m = Memory(private_setup(board, 0), 0, first)
    for i, event in enumerate(line[:-1], 1):
        m.push(event)
        if event[0] == 1 and event[3] == 1 and m.history[-1][4] == 11:
            proposal = rescue(m.decision(), allow_contested=allow_contested)
            if proposal:
                yield i, proposal
