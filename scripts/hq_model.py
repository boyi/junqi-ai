"""Information-set estimates for two still-possible enemy headquarters."""

from math import log1p
from typing import NamedTuple

from junqi.agents.inference import neural_prior
from junqi.envs.game import CAMPS
from junqi.models.engagement import posterior
from junqi.search.containment import mobility_bounds
from junqi.search.endgame import mobile, terminal_moves
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard, entrances
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices


class Offer(NamedTuple):
    attack: tuple
    other: tuple
    prior: float
    clues: tuple
    context: tuple


def clues(v, ev, h, rows):
    """All features relative to one possible flag, never its real location."""
    adjacent = entrances(h)
    history = [e for e in v.history if e[0] and e[2] in adjacent]
    f = [
        sum(j == h for _, j in v.actions),
        log1p(len(history)),
        log1p(sum(bool(e[3]) for e in history)),
        sum(v.board[i] > 0 for i in adjacent),
    ]
    for i in (h + 5, 0 if h == 1 else 4, 2):
        domain = ev.options[i]
        home = ev.location.get(i) == i and not ev.steps[i]
        f.extend(
            (
                home,
                i not in ev.location,
                bool(ev.steps[i]),
                11 in domain,
                domain == {11},
                10 in domain,
                rows[i][10],
                len(domain) / 12,
                sum(j == i for _, j in v.actions),
                log1p(ev.kills[i]),
            )
        )
    return tuple(map(float, f))


def evidence(actor, v, ev):
    raw = actor.search.distribution(ev, v.history)
    pred = posterior(actor.search, v, ev, raw).tolist()
    rows = dict(zip(ORIGINS, pred, strict=True))
    a, b = rows[1][11], rows[3][11]
    if a + b <= 0:
        raise ValueError("missing flag mass")
    return rows, a / (a + b)


def compare(actor, v, old):
    """Build the two proposals before reading any training outcomes."""
    check(v)
    if old not in v.actions:
        raise ValueError("illegal baseline")
    if (
        v.board[1] != -13
        or v.board[3] != -13
        or not any(j in (1, 3) for _, j in v.actions)
    ):
        return None
    ev = Evidence(v.history, stable_sampling=True)
    g = Guard(v, ev)
    if (
        g.danger
        or g.forced
        or not all(12 in g.known[h] for h in (1, 3))
        or terminal_moves(v, g)[0]
    ):
        return None
    candidates = choices(v, guard=g)
    probes = candidates & g.probes
    if old not in candidates or not probes:
        return None
    prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))

    def pick(options):
        return min(options, key=lambda a: (-prior[a], a))

    if old in probes:
        attack = old
        other_flag = {a for a in probes if a[1] != old[1]}
        pool = other_flag or candidates - g.probes - g.losses - g.hangs - g.waste
        if not pool:
            return None
        other = pick(pool)
    else:
        attack = pick(probes)
        other = old
    new = other if old == attack else attack
    defence = Defence(v, g)
    for depth in (1, 2, 3):
        if defence.check([new], depth, False):
            return None
        if defence.check([old], depth, True) and not defence.check([new], depth, True):
            return None
    rows, left = evidence(actor, v, ev)
    src, h = attack
    prob = left if h == 1 else 1 - left
    x = clues(v, ev, h, rows)
    y = clues(v, ev, 4 - h, rows)
    lo, hi = mobility_bounds(ev)
    n = mobile(v.board, 0)
    rank = v.board[src]
    i, j = other
    features = (
        n / 10,
        lo / 10,
        hi / 10,
        (n - hi) / 10,
        n == 1,
        n <= 3,
        rank / 10,
        rank == 1,
        rank >= 7,
        rank == 9,
        rank == 10,
        sum(a == 1 for a in v.board) / 3,
        sum(a >= 7 and a <= 9 for a in v.board) / 3,
        i == src,
        j in (1, 3),
        j in CAMPS,
        v.board[j] < 0,
        v.board[i] / 10,
        prior[attack],
        prior[other],
        old == attack,
        sum(m[0] == src for m in v.actions) / 10,
        v.quiet / 70,
        len(v.history) / 100,
        len(v.actions) / 30,
        sum(v.board[k] == 11 for k in entrances(v.board.index(12))) / 3,
        sum(v.board[k] < 0 for k in range(45, 60)) / 5,
        sum(v.board[k] > 0 for k in range(10)) / 5,
        max(rows[h][:10]),
        rows[h][10],
    )
    return Offer(attack, other, prob, x + y, tuple(map(float, features)))
