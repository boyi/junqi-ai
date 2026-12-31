"""Replay a proposed attack exhaustively. No engine attack-search calls here."""

from collections import Counter
from dataclasses import dataclass

from junqi._engine import moves

from junqi.search.evidence import Evidence, combat
from junqi.search.paired_reply import check
from junqi.search.sampling import supported


@dataclass
class State:
    board: list
    known: dict
    quiet: int


def replies(s, precise=True):
    """Ordinary and engineer geometry on the same occupied board."""
    mobile = {i: frozenset(x for x in rs if x <= 10) for i, rs in s.known.items()}
    ordinary = list(s.board)
    active = list(s.board)
    for i, rs in mobile.items():
        if rs:
            ordinary[i] = -2
            active[i] = -1 if 1 in rs else -2
    straight = set(moves(ordinary, 1))
    for m in moves(active, 1):
        yield m, mobile[m[0]] if not precise or m in straight else frozenset({1})


def advance(s, m, attackers=None):
    """For a fixed visible move, coalesce all identities with the same result."""
    i, j = m
    away = attackers is not None
    unknown = i if away else j
    by_result = {}
    if not s.board[j]:
        by_result[0] = attackers
    else:
        for r in attackers if away else s.known[j]:
            result = combat(r, s.board[j]) if away else combat(s.board[i], r)
            if result == 4:
                if away:
                    raise ValueError("enemy can take our flag")
                continue
            by_result.setdefault(result, set()).add(r)
    for result, ranks in by_result.items():
        board = s.board.copy()
        known = s.known.copy()
        known.pop(unknown, None)
        board[i] = 0
        if result == 3:
            board[j] = 0
        elif result != 2:
            board[j] = s.board[i]
        if (away and result in (0, 1)) or (not away and result == 2):
            known[j] = frozenset(ranks)
        yield (i, j, result), State(board, known, 0 if result else s.quiet + 1)


def verify(proof, *, precise=True):
    check(proof.root)
    seen = set()
    counts = Counter()

    def visit(s, path):
        m = proof.choices.get(path)
        if len(path) >= 2 * proof.depth or s.quiet >= 70 or m not in moves(s.board, 0):
            raise ValueError("missing, late or illegal action")
        if path in seen:
            raise ValueError("duplicate public path")
        seen.add(path)
        counts["decisions"] += 1
        flags = [i for i, rs in s.known.items() if 12 in rs]
        if not flags:
            raise ValueError("missing flag")
        if flags == [m[1]]:
            counts["captures"] += 1
            return
        for a, q in advance(s, m):
            response = False
            for reply, ranks in replies(q, precise):
                response = True
                if q.quiet >= 70:
                    raise ValueError("draw before reply")
                counts["replies"] += 1
                for b, r in advance(q, reply, ranks):
                    visit(r, path + (a, b))
            if not response:
                counts["blockades"] += 1

    v = proof.root
    known = supported(Evidence(v.history))
    if set(known) != {i for i, x in enumerate(v.board) if x < 0}:
        raise ValueError("inconsistent public board")
    visit(State(list(v.board), known, v.quiet), ())
    if seen != set(proof.choices):
        raise ValueError("unreachable action in proof")
    return counts
