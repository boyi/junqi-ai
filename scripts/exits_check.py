"""Independent enumeration of common replies using game rules and public outcomes."""

from collections import Counter
from time import perf_counter

from junqi._engine import Game, moves, reply_reserve

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import reserve
from scripts import intercept_check as audit

ck = audit.ck


def table(v, m):
    d = reserve.p.Defence(v)
    raw = reply_reserve(v.board, d.masks, v.quiet, m)
    if not raw:
        raise ValueError("missing guarantees")
    actual = {(a, outcome): (short, long) for a, outcome, short, long in raw}
    if len(actual) != len(raw):
        raise ValueError("split observation")
    _, away = next(ck.advance(ck.position(v), m))
    counts = Counter(tables=1)
    for a, ranks in ck.replies(away):
        for (_, _, result), home in ck.advance(away, a, ranks):
            short, long = [], []
            for b in moves(home.board, 0):
                if len(short) < 2 and ck.safe(home, b):
                    short.append(b)
                if audit.covers(home, b, 2):
                    long.append(b)
                if len(long) == len(short) == 2:
                    break
            if not short or actual.pop((a, result)) != (short, long):
                raise ValueError("different safe replies")
            counts.update(branches=1, gaps=int(not long), narrow=int(len(long) < 2))
    if actual:
        raise ValueError("extra observation")
    return counts


def blind(actor, plan, warned):
    v = plan.root
    known = ck.position(v).known
    sources = sorted(
        (i for i, rs in known.items() if len(rs) > 1),
        key=lambda i: (1 not in known[i], -len(known[i]), i),
    )
    if not sources:
        return Counter(fixed=1), []
    k = sources[0]
    h = list(map(reserve.p.event, v.history))
    times = []
    for rank in (min(known[k]), max(known[k])):
        b = audit.rail.sample(v, k, rank)
        for seat in (0, 1):
            initial = [-x for x in b[::-1]] if seat else b
            first = h[0][0] ^ seat
            game = Game(initial, first)
            events = []
            for e in h:
                y = game.step(rotate(e[1:3], seat))
                if tuple(reverse(y) if seat else y) != tuple(e):
                    raise ValueError("incompatible assignment")
                events.append(y)
            u = reconstruct(private_setup(initial, seat), seat, first, events)
            if u != v or game.is_terminal():
                raise ValueError("changed observation")
            start = perf_counter()
            if reserve.propose(actor, u, plan.old, warned) != plan:
                raise ValueError("assignment affected decision")
            times.append((perf_counter() - start) * 1000)
    return Counter(contrast=1, runs=len(times)), times
