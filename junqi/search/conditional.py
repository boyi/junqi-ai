"""Compare a rear attack and one alternative under an uncertain mine probability."""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate
from math import fsum, sqrt
from random import Random
from statistics import stdev
from zlib import crc32

import torch

from junqi._engine import raids
from junqi.search.joint import LAYOUTS, SHIELD
from junqi.search.paired import advance
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation, estimates

DRAWS = 12


@dataclass(frozen=True)
class Stratum:
    mine: bool
    mass: float
    ids: tuple[int, ...]
    cdf: tuple[float, ...]
    seed: int


def split(probs, target, seed):
    """Keep a stratum's draws stable when its total posterior mass changes.

    The series prior only rescales intact vs broken shields. Neither that
    rescaling nor a change in target odds should reshuffle the rank samples.
    """
    groups = {}
    for k, mass in enumerate(probs.tolist()):
        if mass > 0:
            key = (target in LAYOUTS[k][1:], bool(SHIELD[k]))
            groups.setdefault(key, {})[k] = mass
    for (mine, shield), group in sorted(groups.items()):
        cdf = tuple(accumulate(group.values()))
        yield Stratum(mine, cdf[-1], tuple(group), cdf, seed * 4 + 2 * mine + shield)


def armies(sampler, own, group):
    rng = Random(group.seed)
    for _ in range(DRAWS):
        k = bisect_right(group.cdf, rng.random() * group.mass, hi=len(group.ids) - 1)
        flag, *mines = LAYOUTS[group.ids[k]]
        ranks = sampler.draw(rng, fixed={flag: 12, **dict.fromkeys(mines, 11)})
        board = own.copy()
        for token, rank in ranks.items():
            board[token] = -rank
        yield board


@dataclass(frozen=True)
class Estimate:
    mine: float
    risk: float
    short: float
    long: float
    error: float

    @property
    def accept(self):
        return (
            self.risk <= 1e-12
            and min(self.short, self.long) > 0
            and (self.short + self.long) / 2 > max(0.01, self.error)
        )


def estimate(groups, deltas, odds):
    """Weight paired samples, never the best move in each hidden world.

    Each row contains the change in immediate raid risk and in the two
    horizon values. Compute a standard error on their paired mean, retaining
    the covariance between horizons and independence across strata.
    """
    mass = [g.mass * (odds if g.mine else 1) for g in groups]
    total = fsum(mass)
    weights = [w / total for w in mass]
    risk = short = long = variance = 0.0
    mine = 0.0
    for g, w, rows in zip(groups, weights, deltas, strict=True):
        r, a, b = zip(*rows, strict=True)
        mine += w * g.mine
        risk += w * fsum(r) / len(rows)
        short += w * fsum(a) / len(rows)
        long += w * fsum(b) / len(rows)
        mean = [(x + y) / 2 for x, y in zip(a, b, strict=True)]
        variance += (w * stdev(mean)) ** 2 / len(rows)
    return Estimate(mine, risk, short, long, sqrt(variance))


@torch.no_grad()
def compare(actor, v, ev, pred, probs, actions, *, replica=0):
    """Evaluate both choices on each compatible sample with masked continuations."""
    seed = crc32(str((v.board, v.history, "conditional", replica)).encode())
    sampler = Sampler(ev, [[round(x, 4) for x in row] for row in pred])
    own = opening(v)
    groups = list(split(probs, actions[0][1], seed))
    sims, risks = [], []
    for g in groups:
        for board in armies(sampler, own, g):
            now = list(v.board)
            for cell, token in ev.at.items():
                now[cell] = board[token]
            old, new = raids(now, v.quiet, actions)
            risks.append(int(new) - int(old))
            for action in actions:
                s = Simulation(board, v.history)
                s.move(action)
                sims.append(s)
    changes = [risks]
    for ply in range(2, 9):
        advance(actor.search.replies if ply <= 3 else actor, sims)
        if ply in (4, 8):
            values = list(estimates(actor.search, sims))
            changes.append(
                [b - a for a, b in zip(values[::2], values[1::2], strict=True)]
            )
    rows = list(zip(*changes, strict=True))
    deltas = [rows[i : i + DRAWS] for i in range(0, len(rows), DRAWS)]
    # For fixed conditional distributions the expected gains and raid risk
    # are affine in P(mine). The standard error is convex. Both endpoints
    # passing thus protects every intermediate mixture, including the prior.
    return tuple(estimate(groups, deltas, odds) for odds in (0.5, 1.0, 2.0))
