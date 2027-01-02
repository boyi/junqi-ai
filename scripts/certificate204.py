"""Exercise both public certificates independently of the player on two fixed prefixes."""

import json
from collections import Counter
from pathlib import Path

from junqi._engine import moves

from junqi.envs.game import private_setup, reconstruct
from junqi.search import bomb_cover204 as policy
from scripts import fresh198, fresh203, relay_audit
from scripts.partition_check import position
from scripts.route_check import advance, replies

PATH = Path(__file__).resolve().parents[1] / "tests/cover204.json"


def examples():
    first, second = json.loads(PATH.read_text())
    _, _, b, f = list(fresh198.openings())[25]
    b, f, h = fresh198.games.orient(b, f, first, 1)
    yield (b, f, h), (44, 38), (44, 48), ((20, 45), (45, 50), (50, 51), (51, 56))
    _, b, f = list(fresh203.openings())[66]
    yield (b, f, second), (21, 15), (43, 44), ((50, 51), (42, 46), (46, 51), (51, 56))


def loss(s, m, path, totals):
    """Take the flag as soon as possible. Otherwise follow the indicated rush."""
    if m not in moves(s.board, 0) or 12 in s.known.get(m[1], ()):
        raise ValueError("illegal defence or possible flag counterattack")
    for _, away in advance(s, m):
        if away.quiet >= 70:
            raise ValueError("draw")
        b = away.board.copy()
        for x, ranks in away.known.items():
            b[x] = -max(ranks)
        actions = moves(b, 1)
        if any(b[y] == 12 for _, y in actions):
            totals[5 - len(path)] += 1
            continue
        if len(path) <= 1 or path[0] not in actions:
            raise ValueError(("missed forced reply", m, path))
        for _, home in advance(away, path[0], away.known[path[0][0]]):
            legal = moves(home.board, 0)
            if not legal:
                totals["blocked"] += 1
            elif home.quiet >= 70:
                raise ValueError("draw after attack")
            for candidate in legal:
                loss(home, candidate, path[1:], totals)


def independent(legal):
    """One enemy turn cannot eliminate two disjoint one-edge exits."""
    first = None
    for i, j in legal:
        if abs(i // 5 - j // 5) + abs(i % 5 - j % 5) == 1:
            if first is None:
                first = i, j
            elif i != first[0] and j != first[1]:
                return True
    return False


def hold(s, m, depth, counts, answers=None):
    if m not in moves(s.board, 0):
        raise ValueError("unplayable defence")
    for _, away in advance(s, m):
        if away.quiet >= 70:
            raise ValueError("unexpected deadline")
        if depth == 1 and independent(moves(away.board, 0)):
            if any(away.board[a[1]] == 12 for a, _ in replies(away)):
                raise ValueError("flag exposed")
            counts["disjoint"] += 1
            continue
        for attack, ranks in replies(away):
            for event, home in advance(away, attack, ranks):
                legal = moves(home.board, 0)
                if not legal:
                    raise ValueError("blockaded")
                counts[depth] += 1
                if depth == 1:
                    continue
                if answers is not None:
                    candidate = answers.pop(event)
                else:
                    legal.sort(key=lambda a: (a[1] != attack[1], a[1] < 45))
                    # The engine proposes a response. Recursion checks it using
                    # only ordinary movement, ranks, outcomes and terminal rules.
                    candidate = relay_audit.pick(home, legal, depth - 1)
                hold(home, candidate, depth - 1, counts)


def verify(args, old, move, path):
    b, f, h = args
    v = reconstruct(private_setup(b, 0), 0, f, h)
    d = policy.danger(v, old)
    if not d:
        raise ValueError("missed alarm")
    replies_by_event = policy.cover(d, move)
    if not replies_by_event:
        raise ValueError("missing cover")
    before, after = Counter(), Counter()
    s = position(v)
    loss(s, old, path, before)
    print("loss", old, before, flush=True)
    hold(s, move, 4, after, replies_by_event)
    if replies_by_event:
        raise ValueError("extra events")
    print("cover", move, after, flush=True)


if __name__ == "__main__":
    for example in examples():
        verify(*example)
