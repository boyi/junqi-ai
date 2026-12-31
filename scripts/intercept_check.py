"""Independent outcome tree and both-seat referee for a staged rail attack."""

from collections import Counter

from junqi._engine import moves

from junqi.envs.game import reconstruct
from junqi.search import intercept as policy
from scripts import rail_check as rail

ck = rail.ck


def trace(v, old, raid):
    s = ck.position(v)
    source, station = raid
    flag = v.board.index(12)
    if (
        old not in v.actions
        or v.board[old[1]]
        or 1 not in s.known.get(source, ())
        or not 0 <= station < 30
        or (station != old[0] and v.board[station])
        or old[1] == station
    ):
        raise ValueError("bad premise")
    s.known[source] = frozenset({1})

    def visit(state, move, path):
        if 12 in state.known.get(move[1], ()):
            raise ValueError("defender could capture flag")
        tree = {}
        for x, q in ck.advance(state, move):
            a = path[:2]
            if q.quiet >= 70 or 1 not in dict(ck.replies(q)).get(a, ()):
                raise ValueError("route stopped")
            children = {}
            if len(path) > 2:
                for y, r in ck.advance(q, a, {1}):
                    options = moves(r.board, 0)
                    if r.known.get(a[1]) != {1} or (options and r.quiet >= 70):
                        raise ValueError("failed entry")
                    children[y] = {m: visit(r, m, path[1:]) for m in options}
                if not children:
                    raise ValueError("missing attack")
            tree[x] = (a, children)
        if not tree:
            raise ValueError("missing move")
        return tree

    return visit(s, old, (source, station, flag - 5, flag))


def exercise(v, old, raid):
    tree = trace(v, old, raid)
    army = rail.sample(v, raid[0])
    lines = ck.exercise(army, v, old, tree, 0)
    if not lines or lines != ck.exercise(army, v, old, tree, 1):
        raise ValueError("referee disagrees across seats")
    return lines


def covers(s, m, depth):
    """AND across observations, OR over a common legal continuation."""
    if depth == 1:
        return ck.safe(s, m)
    for _, q in ck.advance(s, m):
        if q.quiet >= 70:
            continue
        for a, rs in ck.replies(q):
            if q.board[a[1]] == 12:
                return False
            for _, r in ck.advance(q, a, rs):
                choices = moves(r.board, 0)
                if not choices or (
                    r.quiet < 70 and not any(covers(r, b, depth - 1) for b in choices)
                ):
                    return False
    return True


def verify(p):
    v = p.root
    total = Counter(covered=len(ck.guard(v, p.move)))
    if p.full and not covers(ck.position(v), p.move, 3):
        raise ValueError("third round uncovered")
    h = list(map(policy.event, v.history))
    for raid in p.raids:
        lines = exercise(v, p.old, raid)
        total["raids"] += 1
        total["leaves"] += len(lines)
        total["flag"] += sum(x[-1][3] == 4 for x in lines)
        # When the same quiet staging action is still possible, check a
        # single public continuation against all identities and responses.
        s = ck.position(v)
        _, q = next(ck.advance(s, p.move))
        if q.board[raid[1]] or raid not in dict(ck.replies(q)):
            continue
        line = h + [(0, *p.move, 0, -1, -1), (1, *raid, 0, -1, -1)]
        u = reconstruct(policy.opening(v), 0, h[0][0], line)
        opts = policy.holds(policy.Defence(u), u.actions, 2)
        if not opts:
            raise ValueError("lost after staging")
        total["third"] += 1
        total["covered"] += len(ck.guard(u, min(opts)))
    return total
