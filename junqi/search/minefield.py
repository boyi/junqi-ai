"""Soft flag and mine frequencies, conditioned on the publicly feasible armies."""

from functools import lru_cache
from math import isfinite

from junqi.search.evidence import ORIGINS
from junqi.search.joint import LAYOUTS, NEAR, feasible

COVER = tuple(int(n) for n in NEAR)
MOBILE = frozenset(range(1, 11))


def weights(prior):
    if len(prior) != 4 or not all(isfinite(p) and 0 < p <= 1 for p in prior):
        raise ValueError("expected four positive minefield weights")
    return tuple(prior)


@lru_cache(maxsize=4096)
def marginals(domains, prior):
    # Start with per-square constraints. A locally possible placement
    # may make the remaining 21 ranks impossible to match simultaneously.
    fixed = {i for i in range(10) if not MOBILE.intersection(domains[i])}
    candidates = tuple(
        k
        for k, layout in enumerate(LAYOUTS)
        if 12 in domains[layout[0]]
        and all(11 in domains[i] for i in layout[1:])
        and fixed.issubset(layout)
    )
    ids = feasible(domains, candidates)
    if not ids:
        raise ValueError("no compatible flag and mine layout")
    mines = [0.0] * 10
    flags = [0.0] * 10
    total = 0.0
    for k in ids:
        # Count each feasible layout once, independent of how many
        # officer permutations complete the army.
        flag, *cells = LAYOUTS[k]
        p = prior[COVER[k]]
        total += p
        flags[flag] += p
        for i in cells:
            mines[i] += p
    return tuple((m / total, f / total) for m, f in zip(mines, flags, strict=True))


def field(ev, prior):
    return marginals(tuple(frozenset(ev.options[t]) for t in ORIGINS), prior)


def blend(ev, rows, prior, share):
    # Preserve the network's conditional odds between mobile ranks.
    # Do not change Evidence, hard rank supports, or legal moves.
    out = list(rows)
    for i, (mine, flag) in enumerate(field(ev, prior)):
        row = rows[i]
        z = sum(row[:10])
        # Keep the original prediction if it has no mobile mass.
        # The conditional odds are undefined on that row.
        if z <= 0:
            continue
        scale = (1 - share) + share * max(0.0, 1 - mine - flag) / z
        out[i] = [r * scale for r in row[:10]] + [
            (1 - share) * row[10] + share * mine,
            (1 - share) * row[11] + share * flag,
        ]
    return out


def targets(v, guard):
    return {
        j
        for _, j in v.actions
        if j < 10 and j not in (1, 3) and 11 in guard.known.get(j, ())
    }


def relevant(v, guard):
    return not guard.forced and not guard.danger and bool(targets(v, guard))
