"""Compare two attackers at the same possible mine, using the acting view only."""

import torch

from junqi.agents.inference import neural_prior
from junqi.models.engagement import posterior
from junqi.models.shield import distribution
from junqi.search.attack import prove
from junqi.search.blockade import analyze
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import ORIGINS
from junqi.search.joint import MINES
from junqi.search.rescue import Defence
from junqi.search.safety import choices


def potential(v, m):
    i, j = m
    return 7 <= v.board[i] <= 9 and j < 10 and v.board[j] == -13 and not v.moved[j]


def engineers(v, j):
    return [m for m in v.actions if m[1] == j and v.board[m[0]] == 1]


def uncertain(guard, j):
    ranks = guard.known[j]
    return 11 in ranks and len(ranks) > 1 and 12 not in ranks


@torch.no_grad()
def estimates(search, net, v, ev, g):
    """One row per rear square. No conditioning on the game's actual army."""
    ranks = posterior(search, v, ev, search.distribution(ev, v.history))
    joint = distribution(net, v.history) @ MINES.double()
    out = {}
    for j in range(10):
        if j not in g.known or v.moved[j] or not uncertain(g, j):
            continue
        if ev.at[j] != j:
            raise ValueError("unmoved target changed origin")
        row = ranks[ORIGINS.index(j)]
        total = sum(float(row[r - 1]) for r in sorted(g.known[j]))
        if total <= 0:
            raise ValueError("zero feasible rank mass")
        out[j] = (float(row[10]) / total, float(joint[j]))
    return out


def alternative(actor, v, old, g):
    if not potential(v, old) or not uncertain(g, old[1]):
        return None
    pool = engineers(v, old[1])
    if not pool or g.danger or g.forced or g.probes or g.mates:
        return None
    if terminal_moves(v, g)[0] or prove(v, g.known)[1] or analyze(v, old).can_win:
        return None
    safe = choices(v, guard=g) - g.waste - g.hangs - g.losses
    if old not in safe:
        return None
    proof = Defence(v, g)
    pool = proof.check([m for m in pool if m in safe], 2, True)
    if proof.check([old], 3, True):
        pool = proof.check(sorted(pool), 3, True)
    legal = [m for m in v.actions if m in pool and not analyze(v, m).can_lose]
    if not legal:
        return None
    prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    return max(legal, key=prior.__getitem__)
