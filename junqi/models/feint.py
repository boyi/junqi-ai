"""Read the public signal of an advance and estimate the response from our seat."""

from math import log1p

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.sampling import supported


def eligible(v, move):
    i, j = move
    return 2 <= v.board[i] <= 10 and not v.board[j] and j not in CAMPS | BASES


def origin(history, cell):
    """Follow our moving token backwards, including combat wins on either turn."""
    steps = wins = 0
    for away, i, j, k, *_ in reversed(history):
        if j != cell:
            continue
        if away:
            if k != 2:
                raise ValueError("broken friendly track")
            wins += 1
        else:
            if k not in (0, 1):
                raise ValueError("invalid arrival")
            wins += k
            steps += 1
            cell = i
    return cell, steps, wins


def coords(i):
    return [i // 5 / 11, abs(i % 5 - 2) / 2]


def encode(search, v, move):
    """No access to the responder's legal moves, setup or private observations."""
    check(v)
    if move not in v.actions or not eligible(v, move):
        raise ValueError("expected a quiet advance")
    i, j = move
    # Ordinary officers share a railway geometry. Engineers turning a corner
    # cannot capture any of the eligible officers and do not define a challenge.
    b = after([r if r >= 0 else -2 for r in v.board], i, j)
    cells = [a for a, dst in moves(b, 1) if dst == j]
    if not cells:
        return
    ev = Evidence(v.history, stable_sampling=True)
    ranks = supported(ev)
    cells = [a for a in cells if min(ranks[a]) <= 10]
    if not cells:
        return
    raw = search.distribution(ev, v.history).tolist()
    rank = v.board[i]
    tag, steps, wins = origin(v.history, i)
    prev = v.history[-1] if v.history else None
    contacts = {d for s, d in moves(b, 0) if s == j and b[d] < 0}
    start = {d for s, d in v.actions if s == i and v.board[d] < 0}
    offers = []
    for a in cells:
        t = ev.at[a]
        p = raw[ORIGINS.index(t)]
        p = [q if r in ranks[a] else 0 for r, q in enumerate(p, 1)]
        z = sum(p)
        if not z:
            raise ValueError("missing rank support")
        p = [q / z for q in p]
        back = after(b, a, j)
        cover = [back[u] for u, d in moves(back, 0) if d == j]
        peak = max(cover, default=0)
        offers.append(
            [
                sum(p[rank:9]),
                sum(p[max(rank, peak) : 9]),
                sum(p[6:9]),
                p[9],
                sum(p[: rank - 1]),
                sum(p[10:]),
                peak / 10,
                len(cover),
                a in contacts,
                a in start,
                a in CAMPS,
                v.moved[a],
                log1p(ev.steps[t]),
                log1p(ev.kills[t]),
                bool(prev and a == prev[2]),
                *coords(a),
            ]
        )
    return [
        rank / 10,
        rank == 10,
        *coords(tag),
        *coords(i),
        *coords(j),
        log1p(steps),
        log1p(wins),
        i in CAMPS,
        abs(i // 5 - j // 5) / 11,
        abs(i % 5 - j % 5) / 4,
        (i - j) % 5 == 0,
        log1p(len(v.history)),
        v.quiet / 10,
        -12 in v.board,
        sum(r > 0 for r in b) / 25,
        sum(r < 0 for r in b) / 25,
        len(start),
        len(contacts),
        len(cells),
        bool(prev and prev[3]),
        bool(prev and prev[1] == j),
        *[max(col) for col in zip(*offers, strict=True)],
        *max(offers),
    ]


WIDTH = 24 + 2 * 17
