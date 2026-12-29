"""Predict the value of opening a mine lane. All inputs precede the referee's reply."""

from dataclasses import dataclass
from math import fsum, isfinite, log1p

import torch

from junqi._engine import moves
from junqi.envs.game import BASES
from junqi.models.engagement import posterior
from junqi.models.reaction import probabilities
from junqi.models.shield import distribution
from junqi.search.corridor import approaches, feasible, outcomes
from junqi.search.evidence import ORIGINS, Evidence, turns
from junqi.search.guard import after, entrances
from junqi.search.joint import FLAGS, MINES
from junqi.search.sampling import supported


@dataclass(frozen=True)
class Exchange:
    open_path: float
    probe: float
    counter: float
    isolated: float
    retake: float
    remove: float
    ignored: float


def recapture(board, j, x, ranks, prior):
    """One public choice against all possible surviving attackers, not rank-by-rank play."""
    projected = after(board, x, j)
    follow = [board[i] for i, d in moves(projected, 0) if d == j]
    attackers = sorted(r for r in ranks if r <= 10)
    if not attackers:
        raise ValueError("immobile counterattacker")
    weights = [max(1e-12, prior[r - 1]) for r in attackers]
    total = fsum(weights)
    # An engineer or bomb taking our engineer disappears too. No follow-up
    # is then required. A bomb of our own can trade, but cannot take the post.
    best = max((r for r in follow if r < 10), default=0)
    win = trade = alone = 0.0
    for r, w in zip(attackers, weights, strict=True):
        if r in (1, 10):
            trade += w
        elif not follow:
            alone += w
        else:
            if best > r:
                win += w
            if best >= r or 10 in follow:
                trade += w
    return alone / total, win / total, trade / total


def replies(net, b, history, engineer, j, prior):
    """Conditional line after a compatible quiet enemy reply and mine clearance."""
    cleared = after(b, engineer, j)
    post = history + ((0, engineer, j, 1, 1, -1, -1),)
    weights = probabilities(net, cleared, post, 0)
    evidence = Evidence(post, stable_sampling=True)
    ranks = supported(evidence)
    occupied = {i for i, r in enumerate(cleared) if r}
    counter = alone = win = remove = ignored = 0.0
    for (x, d), p in weights.items():
        if d == j:
            token = evidence.at[x]
            opts = {1} if turns(x, d, occupied) else ranks[x]
            a, w, r = recapture(cleared, j, x, opts, prior[token])
            counter += p
            alone += a * p
            win += w * p
            remove += r * p
        elif not cleared[d]:
            # Count quiet refusals only. Other captures can end the game.
            ignored += p
    return counter, alone, win, remove, ignored


def exchange(net, v, known, stage, j, prior):
    """Weight partial continuations by both predicted replies, without renormalizing."""
    b = after(list(v.board), *stage)
    if stage not in v.actions or v.board[stage[1]] or not approaches(b, j):
        raise ValueError("expected a quiet opening")
    if v.board[j] != -13 or v.moved[j]:
        raise ValueError("expected a concealed unmoved target")
    history = v.history + ((0, *stage, 0, b[stage[1]], -1, -1),)
    weights = probabilities(net, b, history, v.quiet + 1)
    possible = feasible(b, history, j)
    occupied = {i for i, r in enumerate(b) if r}
    mass = [0.0] * 7
    for (x, d), p in weights.items():
        if x == j:
            continue
        paths = [approaches(y, j) for y in outcomes(b, occupied, known, x, d)]
        if not paths or not all(paths):
            continue
        mass[0] += p
        if b[d] or (x, d) not in possible:
            continue
        mass[1] += p
        h = history + ((1, x, d, 0, 0, -1, -1),)
        second = replies(net, after(b, x, d), h, min(paths[0]), j, prior)
        for k, w in enumerate(second, 2):
            mass[k] += p * w
    return Exchange(*mass)


BASE = (
    "bias",
    "mine",
    "last",
    "officer",
    "engineer",
    "history",
    "old_prior",
    "stage_prior",
)
COST = ("open", "mine_probe", "counter", "isolated", "last_isolated")
PRESSURE = (
    "mine_at_entry",
    "old_pressure",
    "new_pressure",
    "free_threat",
    "retake_threat",
    "retake",
    "remove",
)
NAMES = BASE + COST + PRESSURE


def pressure(board, flags):
    targets = {d for _, d in moves(board, 0) if d in (1, 3)}
    return fsum(flags[f] for f in sorted(targets))


@torch.no_grad()
def encode(search, v, prepared, old, stage, j, prior):
    ev, g, _, _, safe = prepared
    if stage not in safe.get(j, ()):
        raise ValueError("unprotected plan")
    beliefs = posterior(search, v, ev, search.distribution(ev, v.history))
    ranks = dict(zip(ORIGINS, beliefs.tolist(), strict=True))
    line = exchange(search.reaction, v, g.known, stage, j, ranks)
    layout = distribution(search.layout_net, v.history)
    flags = (layout @ FLAGS.double()).tolist()
    mines = layout * MINES[:, j].double()
    p = float(mines.sum())
    entry = fsum(
        float(mines @ FLAGS[:, f].double()) for f in (1, 3) if j in entrances(f)
    )
    b = list(v.board)
    orders = dict(zip(v.actions, prior, strict=True))
    last = sum(r == 1 and i not in BASES for i, r in enumerate(b)) == 1
    values = (
        1.0,
        2 * p - 1,
        last,
        b[stage[0]] >= 7,
        b[stage[0]] == 1,
        len(v.history) / 90,
        log1p(20 * orders[old]) / 3,
        log1p(20 * orders[stage]) / 3,
        line.open_path,
        p * line.probe,
        p * line.counter,
        p * line.isolated,
        p * line.isolated * last,
        entry,
        pressure(after(b, *old), flags),
        pressure(after(b, *stage), flags),
        entry * line.ignored,
        entry * line.retake,
        p * line.retake,
        p * line.remove,
    )
    return tuple(map(float, values))


def validate(weights):
    if (
        not isinstance(weights, list)
        or len(weights) != len(NAMES)
        or any(type(x) is not float or not isfinite(x) or abs(x) > 10 for x in weights)
    ):
        raise ValueError("invalid clearance weights")
    return tuple(weights)


def value(weights, features):
    return fsum(w * x for w, x in zip(weights, features, strict=True))
