"""A masked paired-return model. Only public continuations enter this module."""

from math import fsum, isfinite, sqrt

from junqi.models.clearance_value import NAMES as CLEARANCE
from junqi.search.intent import NAMES as INTENT
from junqi.search.matched import DRAWS, gain

SEEDS = (86013, 86017)
COMMON = (*CLEARANCE, *INTENT, "detour", "same_unit")
ALL = (*COMMON, "old_score", "new_score", "wins", "drops", "spread")
WIDTHS = {"086B": len(COMMON), "086R": len(ALL), "086": len(ALL)}


def signals(old, stage, branches):
    src, via = stage
    dest = {src}
    if src == old[0]:
        dest.add(old[1])
    detour = fsum(
        p for e, p, (i, j) in branches if i == via and j in dest and j != e[2]
    )
    return (detour, float(src == old[0]))


def summarize(pairs):
    n = len(pairs)
    if n != DRAWS * len(SEEDS):
        raise ValueError("unexpected simulation panel")
    mu = gain(pairs)
    return (
        fsum(a for a, _ in pairs) / n,
        fsum(b for _, b in pairs) / n,
        sum(b > a for a, b in pairs) / n,
        sum(b < a for a, b in pairs) / n,
        sqrt(fsum((b - a - mu) ** 2 for a, b in pairs) / n),
    )


def validate(state):
    if not isinstance(state, dict) or state.keys() != WIDTHS.keys():
        raise ValueError("invalid matched-arm configuration")
    result = {}
    for tag, width in WIDTHS.items():
        group = state[tag]
        if not isinstance(group, list) or len(group) != 5:
            raise ValueError("expected full and four leave-source-out estimates")
        if any(
            not isinstance(w, list)
            or len(w) != width
            or any(type(v) is not float or not isfinite(v) or abs(v) > 10 for v in w)
            for w in group
        ):
            raise ValueError("bad return coefficients")
        result[tag] = tuple(tuple(w) for w in group)
    return result


def scores(models, features):
    if len(features) != len(ALL) or not all(map(isfinite, features)):
        raise ValueError("invalid features")
    return {
        tag: tuple(
            fsum(x * y for x, y in zip(features[: WIDTHS[tag]], w, strict=True))
            for w in group
        )
        for tag, group in models.items()
    }
