"""Two decision points, observing exactly one opponent reply between them."""

from dataclasses import dataclass

from junqi.agents.inference import neural_prior
from junqi.models import regroup
from junqi.models.assault import distance
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check

WIDTH = regroup.WIDTH + 18


@dataclass(frozen=True)
class Intention:
    at: int
    bomb: tuple[int, int]
    instead: tuple[int, int]

    def matches(self, v, old):
        h = v.history
        return (
            len(h) == self.at + 2
            and self.at >= 2
            and old == self.bomb
            and h[-4][0] == 0
            and h[-4][2:5] == (old[0], 0, 10)
            and h[-2][0] == 0
            and h[-2][1:3] == self.instead
            and h[-1][0] == 1
            and v.board[old[0]] == 10
        )


def features(v, prior, old, k, guard, *, second):
    rows = regroup.features(v, prior, old, k, guard, bomb_event=-4 if second else -2)
    ev = Evidence(v.history)
    h = v.history
    _, src, dst, out, *_ = h[-1]
    who = ev.at.get(dst) if out in (0, 1) else None
    previous = h[-3] if len(h) >= 3 else None
    same = bool(
        previous and previous[0] == 1 and previous[3] in (0, 1) and previous[2] == src
    )
    common = [
        second,
        min(ev.steps.get(who, 0), 6) / 6,
        min(ev.kills.get(who, 0), 4) / 4,
        same,
        bool(same and previous[3] == 1 and out == 1),
        bool(same and previous[1] == dst),
        min(guard.known[dst]) / 10 if who is not None else 0.0,
        max(guard.known[dst]) / 10 if who is not None else 0.0,
        len(guard.known[dst]) / 10 if who is not None else 0.0,
        sum(n > 0 for n in ev.kills.values()) / 10,
        h[-2][3] == 1,
        h[-2][4] / 10,
    ]
    for row, (i, j) in zip(rows, (old, v.actions[k]), strict=True):
        token = ev.at.get(j)
        row.extend(
            common
            + [
                i == h[-2][2],
                j == h[-2][1],
                j == dst and who is not None,
                min(ev.kills.get(token, 0), 4) / 4,
                min(ev.steps.get(token, 0), 6) / 6,
                distance(j, dst) / 14,
            ]
        )
        if len(row) != WIDTH:
            raise ValueError("invalid decision width")
    return rows


def options(actor, v, old, plan=None):
    """Only consider a second change if the incumbent really resumes the old move."""
    check(v)
    if plan is None:
        if not regroup.repeat(v, old):
            return None
    elif not plan.matches(v, old):
        return None
    prior = neural_prior(actor, v)
    offer = regroup.other(v, prior)
    if offer is None:
        return None
    k, guard = offer
    x = features(v, prior, old, k, guard, second=plan is not None)
    return {"t": len(v.history), "moves": [old, v.actions[k]], "x": x}
