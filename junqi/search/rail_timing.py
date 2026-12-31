"""Two decisions about the same defence, made from private observations."""

from dataclasses import dataclass

from junqi._engine import moves
from junqi.envs.game import Action, View
from junqi.search import rail_alarm as rail
from junqi.search import rail_gain as gain
from junqi.search.blockade import feasible
from junqi.search.evidence import ORIGINS, Evidence, combat


@dataclass(frozen=True)
class Risk:
    source: int
    kind: str
    results: tuple[int, ...]
    possible: tuple[int, ...]


@dataclass(frozen=True)
class Offer:
    root: View
    old: Action
    move: Action
    signals: tuple[Risk, ...]
    holds_three: bool
    choices: int


def candidates(v, old):
    """Reverse only the long railway part, optimistically clearing both ends."""
    gate = v.board.index(12) - 5
    b = list(v.board)
    b[old[0]] = b[old[1]] = 0
    if b[gate] not in (0, 11):
        return ()
    b[gate] = 1
    return tuple(sorted(j for i, j in moves(b, 0) if i == gate and j < 30 and b[j] < 0))


def outcomes(v, old, ev, known, k):
    """Condition on this engineer and keep only jointly realizable combats."""
    src, dst = old
    if not v.board[dst]:
        return (0,)
    options = ev.options.copy()
    options[ev.at[k]] = {1}
    by_result = {}
    for r in known[dst]:
        by_result.setdefault(combat(v.board[src], r), set()).add(r)
    possible = []
    for result, support in sorted(by_result.items()):
        options[ev.at[dst]] = support
        if feasible(options):
            possible.append(result)
    if not possible:
        raise ValueError("inconsistent engineer")
    return tuple(possible)


def routes(d, old, cells):
    v = d.v
    known = d.guard.known
    gate = v.board.index(12) - 5
    boards = rail.after(v, old, known)
    if not boards:
        return ()
    src, dst = old
    keys = (
        sorted({combat(v.board[src], r) for r in known[dst]}) if v.board[dst] else [0]
    )
    after = dict(zip(keys, boards, strict=True))
    ev = Evidence(v.history)
    _, start, end, *_ = v.history[-1]
    out = []
    for k in cells:
        if 1 not in known[k] or len(known[k]) < 2:
            continue
        possible = outcomes(v, old, ev, known, k)
        results = tuple(z for z in possible if rail.direct(after[z], k, gate, known))
        if not results:
            continue
        if k == end:
            kind = "arrival"
        elif not rail.reaches(v.board, k, gate):
            kind = "own"
        else:
            kind = "front" if start >= 30 else "rear"
        out.append(Risk(k, kind, results, possible))
    return tuple(out)


def propose(actor, v, old):
    rail.check(v)
    if old not in v.actions:
        raise ValueError("illegal baseline")
    if not v.history or v.quiet >= 66 or len(v.actions) < 2:
        return None
    cells = candidates(v, old)
    if not cells:
        return None
    d = rail.Defence(v)
    g = d.guard
    if g.danger or g.forced or old in g.probes or d.check([old], 2, True):
        return None
    signals = routes(d, old, cells)
    if not signals:
        return None
    held = d.check(v.actions, 2, True)
    if not held:
        return None
    safe = rail.screen(v, old, held)
    if not safe:
        return None
    longer = d.check(sorted(safe), 3, True)
    move = rail.pick(actor, v, longer or safe)
    return Offer(v, old, move, signals, bool(longer), len(safe))


def features(actor, offer):
    v = offer.root
    x = gain.local(actor, offer)
    ev = Evidence(v.history)
    pred = actor.search.distribution(ev, v.history).tolist()
    known = rail.Defence(v).guard.known

    def mass(k, cond):
        row = pred[ORIGINS.index(ev.at[k])]
        return sum(row[r - 1] for r in known[k] if cond(r)) / sum(
            row[r - 1] for r in known[k]
        )

    def stake(m):
        i, j = m
        if not v.board[j]:
            return 0.0
        rank = v.board[i]
        return rank * mass(j, lambda r: combat(rank, r) in (2, 3))

    a = stake(offer.old)
    b = stake(offer.move)
    return x + [
        int(any(q.kind == "own" for q in offer.signals)),
        int(all(q.results != q.possible for q in offer.signals)),
        len(offer.signals),
        min(10, offer.choices),
        a,
        b,
        b - a,
        int(v.board[offer.move[0]] >= 7 and v.board[offer.move[1]] < 0),
        int(offer.move[1] // 5 >= 9),
    ]
