"""Estimate the initial flag cover, even when some of its pieces have gone."""

from junqi.models import headquarters as hq
from junqi.search.evidence import Evidence
from junqi.search.guard import entrances
from junqi.search.paired_reply import check
from junqi.search.sampling import match, token_support


def possible(ev, h):
    opts = ev.options.copy()
    opts[h] = opts[h] & {12}
    for i in entrances(h):
        opts[i] = opts[i] & {11}
    try:
        match(opts, sorted(opts, key=lambda i: len(opts[i])))
        return True
    except ValueError:
        return False


def features(v):
    check(v)
    e = Evidence(v.history)
    allowed = token_support(e)
    rings = [possible(e, i) for i in hq.HQ]
    # Do not use game number, side, deployment generator or actual identities.
    x = [1, sum(rings)]
    for cells in (
        (0, 4),
        (6, 8),
        (2,),
        (5, 9),
        (20, 22, 24),
        (26, 28),
        (25, 29),
        (27,),
    ):
        for rank in (1, 9, 10, 11):
            x.append(sum(rank in allowed[i] for i in cells))
            x.append(sum(allowed[i] == {rank} for i in cells))
        x.append(sum(e.steps[i] > 0 for i in cells))
        x.append(sum(i not in e.location for i in cells))
    return rings, x


def probability(model, x, rings, z):
    """Combine three-mine and other openings with an estimated mixture weight."""
    other = hq.Model(model["other"]).left(x)
    if not any(rings):
        return other
    weight = hq.Model(model["gate"]).left(z)
    conditional = (
        float(rings[0]) if sum(rings) == 1 else hq.Model(model["ring"]).left(x)
    )
    return weight * conditional + (1 - weight) * other
