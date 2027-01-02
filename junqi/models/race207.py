"""Two-sided race features evaluated after our quiet move, before their response."""

from functools import lru_cache

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import after, entrances
from junqi.search.paired_reply import check
from junqi.search.sampling import supported

HORIZON = 12


@lru_cache(maxsize=4096)
def exchange(ours, theirs):
    return frozenset(combat(r, s) for r in ours if r <= 10 for s in theirs)


def armed(ranks):
    return min(ranks) <= 10


def forces(b, ranks, side, flags, possible, ordinary):
    """Aggregate open lanes, contacts and attacks on the possible flag approaches.

    An enemy engineer turn only counts for the engineer. An occupied camp
    cannot be attacked. These reach counts are features, not safety proofs.
    """
    gates = set().union(*(entrances(i) for i in flags))
    places = {
        i
        for i, a in ranks.items()
        if (b[i] < 0) == bool(side) and i not in BASES and armed(a)
    }
    mobile = {i for i, j in possible}
    certain = {i for i in mobile if max(ranks[i]) <= 10}
    advanced = {i for i in places if (59 - i if side else i) < 15}
    entries = places & gates
    d = [min(abs(i // 5 - j // 5) + abs(i % 5 - j % 5) for j in flags) for i in mobile]
    hits = set()
    can_take = set()
    can_win = set()
    safe = set()
    mine_clear = set()
    open_lanes = set()
    take_gate = set()
    win_gate = set()
    gates_hit = set()
    approach = set()
    touches = set()
    near = set()
    for i, j in possible:
        if j in gates:
            gates_hit.add(j)
            approach.add(i)
            if not b[j]:
                open_lanes.add(i)
        if (59 - j if side else j) < 10:
            near.add(i)
        if not b[j]:
            continue
        hits.add(j)
        touches.add(i)
        a = ranks[i] if (i, j) in ordinary else frozenset((1,))
        outcomes = exchange(a, ranks[j])
        if outcomes & {1, 3, 4}:
            can_take.add(j)
            if j in gates:
                take_gate.add(i)
        if outcomes & {1, 4}:
            can_win.add(j)
            if j in gates:
                win_gate.add(i)
        if outcomes <= {1, 4} and max(a) <= 10:
            safe.add(j)
        if 11 in ranks[j] and 1 in a:
            mine_clear.add(j)
    enemy_gates = {j for j in gates if b[j] and (b[j] < 0) != bool(side)}

    def best(cells):
        return max((r for i in cells for r in ranks[i] if r < 10), default=0)

    return [
        len(places),
        len(mobile),
        len(certain),
        len(possible),
        len(ordinary),
        len(mobile & CAMPS),
        len(advanced),
        len(advanced & CAMPS),
        min(d, default=12),
        sum(t <= 2 for t in d),
        sum(t <= 3 for t in d),
        best(places),
        best(mobile),
        best(near),
        best(advanced),
        sum(1 in ranks[i] for i in mobile),
        sum(10 in ranks[i] for i in mobile),
        sum(max(ranks[i]) < 10 and min(ranks[i]) >= 6 for i in mobile),
        sum(min(ranks[i]) <= 9 and max(ranks[i]) >= 7 for i in mobile),
        len(near),
        len(touches),
        len(hits),
        len(can_take),
        len(can_win),
        len(safe),
        best(can_win),
        best(safe),
        len(mine_clear),
        len(flags),
        len(entries),
        len(entries & mobile),
        len(gates_hit),
        len(approach),
        len(open_lanes),
        len(take_gate),
        len(win_gate),
        best(approach),
        len(enemy_gates),
        sum(11 in ranks[i] for i in enemy_gates),
        sum(armed(ranks[i]) for i in enemy_gates),
        len({j for _, j in possible if j in flags}),
    ]


class Position:
    def __init__(self, v):
        check(v)
        self.v = v
        self.known = supported(Evidence(v.history))
        self.enemy_flags = {i for i in (1, 3) if 12 in self.known.get(i, ())}
        self.home = {v.board.index(12)}
        if not self.enemy_flags or set(self.known) != {
            i for i, x in enumerate(v.board) if x < 0
        }:
            raise ValueError("inconsistent public identities")
        self.fast = list(v.board)
        self.slow = list(v.board)
        for i, opts in self.known.items():
            self.fast[i] = -min(opts)
            # Only count ordinary routes for pieces which could be non-engineers.
            self.slow[i] = -max(opts)

    def row(self, m):
        i, j = m
        v = self.v
        if m not in v.actions or v.board[j] or v.quiet >= 69:
            raise ValueError("expected a non-drawing quiet move")
        b = after(self.fast, i, j)
        ranks = self.known | {k: frozenset((r,)) for k, r in enumerate(b) if r > 0}
        own = moves(b, 0)
        foe = moves(b, 1)
        certain = set(moves(after(self.slow, i, j), 1))
        # Absence from the certain set can also mean a possible mine.
        # Compute ordinary geometry separately without making mines mobile in play.
        normal = b.copy()
        for k, a in self.known.items():
            if armed(a):
                normal[k] = -2
        regular = set(moves(normal, 1))
        x = forces(b, ranks, 0, self.enemy_flags, own, own)
        y = forces(b, ranks, 1, self.home, foe, regular)
        target = [k for k, z in foe if z == j]
        ring = set().union(*(entrances(k) for k in self.enemy_flags))
        gate = entrances(next(iter(self.home)))
        return tuple(
            x
            + y
            + [
                v.quiet + 1,
                len(v.history) + 1,
                int(any(t[5] >= 0 for t in v.history)),
                len(certain),
                len(target),
                sum((k, j) in certain for k in target),
                sum(
                    1
                    in exchange(
                        ranks[k] if (k, j) in regular else frozenset((1,)), ranks[j]
                    )
                    for k in target
                ),
                b[j],
                b[j] == 1,
                b[j] == 10,
                j in CAMPS,
                j in BASES,
                j in ring,
                j in gate,
                i in ring,
                i in gate,
                sum(k == j for k, z in own),
                sum(k == j and z in ring for k, z in own),
                sum(k == j and b[z] < 0 for k, z in own),
            ]
        )
