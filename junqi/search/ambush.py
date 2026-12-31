"""Answer a quiet challenge without consulting the opposing army."""

from typing import NamedTuple

import torch

from junqi._engine import moves
from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import CAMPS
from junqi.models.ambush import inputs
from junqi.models.ambush_net import independent, predict
from junqi.search.attack import prove
from junqi.search.endgame import terminal_moves
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices


class Risk(NamedTuple):
    bomb: float
    back: float
    larger: float
    value: float


class Pick(NamedTuple):
    move: tuple[int, int]
    risk: Risk
    alternative: Risk | None


def price(ranks, dist, material):
    """Price one local reply, allowing the defender to decline an equal trade."""
    a = torch.tensor(ranks)[:, None, None]
    v = torch.arange(1, 11)[None, :, None]
    b = torch.arange(11)[None, None, :]
    c = torch.tensor(material)
    win = v < a
    reply = win & (b >= a)
    # A bomb or an equal-rank defender is lost on its own recapture.
    payment = (c[a] - c[b] * ((b == 10) | (b == a))).clamp_min(0)
    gain = c[v] * ((v <= a) | (v == 10)) - c[a] * (v >= a) - payment * reply
    stats = [
        (dist * x).sum((1, 2)).tolist()
        for x in (v == 10, reply, (v > a) & (v < 10), gain)
    ]
    return [Risk(*row) for row in zip(*stats, strict=True)]


def eligible(v, m):
    return (
        bool(v.history)
        and 7 <= v.board[m[0]] <= 9
        and v.history[-1][2:4] == (m[1], 0)
        and v.board[m[1]] == -13
        and v.quiet < 48
        and -12 not in v.board
    )


MODES = ("joint", "prior", "relief", "shelter")


def qualify(r):
    return r.bomb + r.back >= 0.45 and r.value <= -0.05


def select(v, old, risks, safe, priors, mode):
    ref = risks[old]
    if not qualify(ref):
        return
    i, j = old
    if mode != "shelter":
        other = [
            m
            for m, r in risks.items()
            if m in safe
            and v.board[m[0]] <= 6
            and r.larger <= 0.25
            and r.value >= ref.value + 0.06
        ]
        if other:
            m = max(other, key=lambda x: (risks[x].value, priors[x]))
            return Pick(m, ref, risks[m])
    if mode == "relief":
        return
    # Do not abandon the contested square or open another rail out of camp.
    camps = [
        m
        for m in v.actions
        if m in safe
        and m[0] == i
        and i not in CAMPS
        and m[1] in CAMPS
        and not v.board[m[1]]
        and (m[1], j) in moves(after(list(v.board), *m), 0)
    ]
    if camps:
        return Pick(max(camps, key=priors.get), ref, None)


@torch.no_grad()
def consider(actor, nets, v, old, modes=MODES):
    check(v)
    if old not in v.actions or not set(modes) <= set(MODES):
        raise ValueError("invalid action or mode")
    if not eligible(v, old) or not modes:
        return {}
    rows = inputs(actor, v)
    x = torch.tensor(list(rows.values()), dtype=torch.float32)
    ranks = [v.board[i] for i, _ in rows]
    tables = {}
    for name in sorted({"prior" if k == "prior" else "joint" for k in modes}):
        dist = independent(x) if name == "prior" else predict(nets, x)
        risks = price(ranks, dist, actor.search.material)
        tables[name] = dict(zip(rows, risks, strict=True))
    if not any(qualify(z[old]) for z in tables.values()):
        return {}
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or terminal_moves(v, g)[0] or prove(v, g.known)[1]:
        return {}
    safe = choices(v, guard=g) - g.losses - g.waste - g.hangs
    if old not in safe:
        return {}
    opts = [
        m
        for m in v.actions
        if m in safe
        and (m in rows and v.board[m[0]] <= 6 or m[0] == old[0] and m[1] in CAMPS)
    ]
    if not opts:
        return {}
    held = d.check(opts, 3, True)
    if not held:
        return {}
    priors = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    out = {}
    for mode in modes:
        risks = tables["prior" if mode == "prior" else "joint"]
        pick = select(v, old, risks, held, priors, mode)
        if pick:
            out[mode] = pick
    return out


def decide(actor, nets, v, used, mode):
    check(v)
    if mode not in MODES:
        raise ValueError("unknown mode")
    p = probabilities(actor, v)
    old = v.actions[p.index(max(p))]
    return old, None if used else consider(actor, nets, v, old, [mode]).get(mode)
