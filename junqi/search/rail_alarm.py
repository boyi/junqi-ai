"""A newly opened engineer route into a flag entrance, from the private view."""

from dataclasses import dataclass

from junqi._engine import defence_lines, moves
from junqi.envs.game import Action, View
from junqi.search.evidence import combat
from junqi.search.paired_reply import check
from junqi.search.partition_cover import pick
from junqi.search.pursuit import screen
from junqi.search.rescue import Defence

MODES = ("joint", "stage", "wide")


@dataclass(frozen=True)
class Signal:
    source: int
    kind: str

    def accepts(self, mode):
        if mode not in MODES:
            raise ValueError("unknown rail defence")
        return (
            mode == "wide"
            or self.kind == "arrival"
            or (mode == "joint" and self.kind == "rear")
        )


@dataclass(frozen=True)
class Plan:
    root: View
    old: Action
    move: Action
    signals: tuple[Signal, ...]
    holds_three: bool

    def accept(self, mode):
        return any(s.accepts(mode) for s in self.signals)


def reaches(board, k, gate):
    if board[k] >= 0 or board[gate] not in (0, 11):
        return False
    b = list(board)
    b[k] = -1
    return (k, gate) in moves(b, 1)


def after(v, m, known):
    """All distinct outcomes after our intended move, without using an army."""
    i, j = m
    results = {combat(v.board[i], r) for r in known[j]} if v.board[j] else {0}
    if 4 in results:
        return []
    boards = []
    for result in sorted(results):
        b = list(v.board)
        b[i] = 0
        if result != 2:
            b[j] = 0 if result == 3 else v.board[i]
        boards.append(b)
    return boards


def direct(b, k, gate, known):
    if not reaches(b, k, gate):
        return False
    q = b.copy()
    q[k], q[gate] = 0, -13
    answers = moves(q, 0)
    # An available recapture or HQ counterattack invalidates this fixed line.
    return bool(answers) and not any(
        j == gate or 12 in known.get(j, ()) for _, j in answers
    )


def reseal(b, src, dst, outcome, own):
    closed = b.copy()
    if not closed[src]:
        closed[src] = -13
    if outcome == 3 and not closed[dst]:
        # A mine at the entrance did not block an engineer before the trade.
        closed[dst] = own
    return closed


def signals(d, old):
    v = d.v
    if not v.history or v.quiet >= 66:
        return ()
    side, src, dst, outcome, own, _, _ = v.history[-1]
    if side != 1:
        raise ValueError("not the opponent's move")
    gate = v.board.index(12) - 5
    known = d.guard.known
    boards = after(v, old, known)
    if not boards:
        return ()
    before = list(v.board)
    before[src], before[dst] = -13, own
    found = []
    for k, ranks in sorted(known.items()):
        if k >= 30 or k == old[1] or 1 not in ranks or len(ranks) < 2:
            continue
        if reaches(before, src if k == dst else k, gate):
            continue
        if not all(direct(b, k, gate, known) for b in boards):
            continue
        if k == dst:
            kind = "arrival"
        else:
            # Reinsert only the squares vacated by their last move. If a
            # second exit opens on our move, count an already open path too.
            if not reaches(v.board, k, gate) and any(
                reaches(reseal(b, src, dst, outcome, own), k, gate) for b in boards
            ):
                continue
            kind = "rear" if src < 30 else "front"
        masks = d.masks.copy()
        masks[k] = 1 << 1
        if defence_lines(v.board, masks, v.quiet, [old], 2, False)[0]:
            found.append(Signal(k, kind))
    return tuple(found)


def propose(actor, v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal original")
    if not v.history or v.quiet >= 66 or len(v.actions) < 2:
        return None
    d = Defence(v)
    g = d.guard
    if g.danger or g.forced or old in g.probes or d.check([old], 2, True):
        return None
    found = signals(d, old)
    if not found:
        return None
    held = d.check(v.actions, 2, True)
    if not held:
        return None
    safe = screen(v, old, held)
    if not safe:
        return None
    longer = d.check(sorted(safe), 3, True)
    return Plan(v, old, pick(actor, v, longer or safe), found, bool(longer))
