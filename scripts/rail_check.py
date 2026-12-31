"""Independently check one explicit route and every possible defensive reply."""

from collections import Counter, deque
from functools import lru_cache

from junqi._engine import moves

from junqi.search.partition_cover import Danger
from scripts import partition_check as ck


@lru_cache(None)
def neighbours(i):
    r, col = divmod(i, 5)
    cells = set()
    if r in (1, 5, 6, 10):
        if col:
            cells.add(i - 1)
        if col < 4:
            cells.add(i + 1)
    if col in (0, 4):
        if 1 < r <= 10:
            cells.add(i - 5)
        if 1 <= r < 10:
            cells.add(i + 5)
    if i in (27, 32):
        cells.add(59 - i)
    return sorted(cells)


def route(b, k, gate):
    """Find an unobstructed railway path, including river crossings."""
    if b[k] >= 0 or b[gate] not in (0, 11):
        return ()
    seen = {k}
    q = deque([(k,)])
    while q:
        path = q.popleft()
        for j in neighbours(path[-1]):
            if j == gate:
                return (*path, j)
            if j not in seen and not b[j]:
                seen.add(j)
                q.append((*path, j))
    return ()


def trace(v, old, source):
    """Prove the stipulated engineer entry, not just some unrelated winning line."""
    s = ck.position(v)
    flag = v.board.index(12)
    gate = flag - 5
    ranks = s.known[source]
    if (
        old not in v.actions
        or source == old[1]
        or 1 not in ranks
        or len(ranks) < 2
        or 12 in s.known.get(old[1], ())
    ):
        raise ValueError("invalid premise")
    s.known[source] = frozenset({1})
    tree = {}
    paths = {}
    for x, q in ck.advance(s, old):
        if q.quiet >= 70:
            raise ValueError("already a draw")
        path = route(q.board, source, gate)
        a = (source, gate)
        if not path or dict(ck.replies(q)).get(a) != frozenset({1}):
            raise ValueError("no engineer entry")
        paths[x] = path
        children = {}
        for y, r in ck.advance(q, a, {1}):
            replies = moves(r.board, 0)
            if not replies or r.quiet >= 70 or r.known.get(gate) != {1}:
                raise ValueError("did not reach flag entrance")
            children[y] = {}
            for b in replies:
                if 12 in r.known.get(b[1], ()):
                    raise ValueError("possible earlier win")
                wins = {}
                for z, end in ck.advance(r, b):
                    take = gate, flag
                    if end.quiet >= 70 or 1 not in dict(ck.replies(end)).get(take, ()):
                        raise ValueError("defender can stop the attack")
                    wins[z] = (take, {})
                if not wins:
                    raise ValueError("missing outcomes")
                children[y][b] = wins
        if not children:
            raise ValueError("missing attack")
        tree[x] = (a, children)
    if not tree:
        raise ValueError("no move")
    return tree, paths


def sample(v, source, rank=1):
    supported = tuple(sorted(ck.position(v).known[source]))
    return ck.draw(
        v, Danger(source, (1,), supported, 0.0), rank, 13400 + source * 16 + rank
    )


def demonstrate(v, m, k, board):
    tree, paths = trace(v, m, k)
    lines = ck.exercise(board, v, m, tree, 0)
    if (
        not lines
        or lines != ck.exercise(board, v, m, tree, 1)
        or any(len(x) != 4 or x[-1][3] != 4 for x in lines)
    ):
        raise ValueError("incomplete double-seat replay")
    return lines, paths[lines[0][0][1:4]]


def verify(plan, board):
    """Only the final retrospective check looks at the actual army."""
    v = plan.root
    counts = Counter(covered=len(ck.guard(v, plan.move)))
    for signal in plan.signals:
        k = signal.source
        lines, path = demonstrate(v, plan.old, k, sample(v, k))
        counts["signals"] += 1
        counts["leaves"] += len(lines)
        counts["distance"] += len(path) - 1
    at = ck.Evidence(v.history).at
    for s in plan.signals:
        if board[at[s.source]] == -1:
            demonstrate(v, plan.old, s.source, board)
            counts["hits"] += 1
    counts["real"] = int(counts["hits"] > 0)
    return counts
