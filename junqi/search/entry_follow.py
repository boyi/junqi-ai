"""If the attacker gets through, can the other side afford to recapture?"""

from dataclasses import dataclass

from junqi._engine import moves
from junqi.envs.game import Action, View, reconstruct
from junqi.search import route_attack as route
from junqi.search.escape_plan import event
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import entrances
from junqi.search.paired_reply import check
from junqi.search.sampling import opening, supported

LIMITS = ((2, 2000), (3, 5000), (4, 9000))
Event = tuple[int, ...]


@dataclass(frozen=True)
class Threat:
    root: View
    move: Action
    arrival: Event
    certain: bool
    counters: dict[Event, route.Proof | None]

    @property
    def covered(self):
        return all(p is not None for p in self.counters.values())


def candidates(v):
    check(v)
    if -12 not in v.board or v.quiet >= 68:
        return []
    f = v.board.index(-12)
    if any(j == f for _, j in v.actions):
        return []
    goals = entrances(f)
    return [m for m in v.actions if m[1] in goals]


def counters(v, a, known):
    """All distinct replies that remove the threat, and any immediate flag loss."""
    i, j = a
    rank = v.board[i]
    after = list(v.board)
    after[i], after[j] = 0, rank
    for k, rs in known.items():
        after[k] = -min(rs)
    regular = list(after)
    for k, rs in known.items():
        if 1 in rs:
            regular[k] = -2
    straight = set(moves(regular, 1))
    for k, d in moves(after, 1):
        if after[d] == 12:
            yield (1, k, d, 4, -1, -1)
        if d != j:
            continue
        possible = known[k] if (k, d) in straight else {1}
        results = {combat(r, rank) for r in possible if r <= 10}
        for outcome in sorted(results & {1, 3}):
            yield (1, k, j, outcome, v.board.index(12) if rank == 9 else -1, -1)


def inspect(v, a, *, budgets=LIMITS):
    """Search only after the public outcome of reaching the flag approach.

    On a miss there is no commitment. On arrival any live reply that leaves the
    attacker on the approach allows immediate capture. An earlier enemy win by
    taking our flag invalidates the entire proposal. A recapture which leaves
    no legal reply is an uncovered branch, never a win.
    """
    if a not in candidates(v):
        raise ValueError("expected a legal move to a revealed flag approach")
    i, j = a
    rank = v.board[i]
    if v.board[j]:
        known = supported(Evidence(v.history))
        results = {combat(rank, r) for r in known[j]}
        if 1 not in results:
            return None
    else:
        results = {0}
    arrival = (0, i, j, int(v.board[j] != 0), -1, -1)
    history = (*v.history, (*arrival[:4], rank, -1, -1))
    after = supported(Evidence(history))
    replies = list(counters(v, a, after))
    if any(e[3] == 4 for e in replies):
        return None
    prefix = [*map(event, v.history), arrival]
    own = opening(v)
    plans = {}
    for e in replies:
        u = reconstruct(own, 0, prefix[0][0], [*prefix, e])
        plans[e] = (
            route.search(u, u.actions[0], route.masks(u), budgets=budgets)
            if u.actions
            else None
        )
    return Threat(v, a, arrival, len(results) == 1, plans)
