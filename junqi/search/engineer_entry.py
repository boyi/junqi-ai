"""118. Compare a high officer's attack with bringing up a reserve engineer."""

from dataclasses import dataclass

import numpy as np
import torch

from junqi._engine import moves, relays
from junqi.agents.inference import neural_prior
from junqi.envs.game import BASES, Action
from junqi.models.engagement import posterior
from junqi.search.access import protect
from junqi.search.balanced import assignments
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard
from junqi.search.inventory import fit
from junqi.search.last_contact import RacePlayer
from junqi.search.matched import starts
from junqi.search.mine_risk import potential, uncertain
from junqi.search.paired_reply import check
from junqi.search.sampling import opening, token_support
from junqi.search.tempo import advance


@dataclass(frozen=True)
class Entry:
    move: Action
    targets: tuple[int, ...]
    mines: tuple[float, float]
    gains: tuple[float, float]


def nearby(j, k):
    return abs(j // 5 - k // 5) + abs(j % 5 - k % 5) <= 1


def routes(v, old, g):
    """A quiet engineer move must open access to this or a neighboring suspect."""
    cells = {
        k
        for k, ranks in g.known.items()
        if k < 10 and v.board[k] == -13 and not v.moved[k] and 11 in ranks
    }
    if any(v.board[i] == 1 and j in cells for i, j in v.actions):
        return {}
    paths = {}
    for i, j in v.actions:
        if v.board[i] != 1 or v.board[j] or j in BASES:
            continue
        board = list(v.board)
        board[i], board[j] = 0, 1
        for x, k in moves(board, 0):
            if x == j and k in cells and nearby(old[1], k):
                paths.setdefault(k, []).append((i, j))
    return protect(v, old, paths, g)


def estimates(search, v, ev):
    support = token_support(ev)
    prior = search.distribution(ev, v.history)
    contact = posterior(search, v, ev, prior)
    return tuple(fit(rows.tolist(), support) for rows in (prior, contact))


def select(actor, v, old, paths, probabilities):
    # The staged engineer should have an actual mine-clearing opportunity.
    credible = {}
    for cell, actions in paths.items():
        mass = sum(p[ORIGINS.index(cell), 10] for p in probabilities)
        if mass > 1:
            for m in actions:
                credible.setdefault(m, {})[cell] = mass
    if not credible:
        return None
    prior = neural_prior(actor, v)

    def key(m):
        targets = credible[m]
        return (
            old[1] in targets,
            len(targets),
            sum(targets.values()),
            prior[v.actions.index(m)],
        )

    best = max((m for m in v.actions if m in credible), key=key)
    return best, tuple(sorted(credible[best]))


def panel(actor, v, ev, probabilities, pair):
    """Pair two moves on every sampled opening. Only a referee tests forced raids."""
    boards = []
    for seed in (1181, 1182):
        for ranks in assignments(v, ev, probabilities.tolist(), tag=seed, count=16):
            start = opening(v)
            for t, r in zip(ORIGINS, ranks, strict=True):
                start[t] = -r
            board = list(v.board)
            for cell, t in ev.at.items():
                board[cell] = start[t]
            before, after = relays(board, v.quiet, pair)
            if after and not before:
                return None
            boards.append(start)
    sims = list(starts(v, *pair, boards))
    for _ in range(256):
        if all(sim.game.is_terminal() for sim in sims):
            break
        advance(actor, sims)
    if not all(sim.game.is_terminal() for sim in sims):
        return None
    rewards = [s.game.get_rewards()[0] for s in sims]
    return (sum(rewards[1::2]) - sum(rewards[::2])) / 2


@torch.no_grad()
def consider(actor, v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    if not potential(v, old) or 1 not in v.board or v.quiet >= 69:
        return None
    ev = Evidence(v.history, stable_sampling=True)
    g = Guard(v, ev)
    if not uncertain(g, old[1]):
        return None
    paths = routes(v, old, g)
    if not paths:
        return None
    try:
        probabilities = estimates(actor.search, v, ev)
        mines = tuple(float(p[ORIGINS.index(ev.at[old[1]]), 10]) for p in probabilities)
        if min(mines) <= 0.5:
            return None
        option = select(actor, v, old, paths, probabilities)
        if not option:
            return None
        move, targets = option
        gains = []
        for rows in probabilities:
            gain = panel(actor, v, ev, rows, (old, move))
            if gain is None or gain < 0:
                return None
            gains.append(gain)
    except (ArithmeticError, np.linalg.LinAlgError):
        return None
    # A single paired result flipping from +1 to -1 costs two points.
    # Keep the old move if that could erase the combined advantage.
    if sum(gains) > 2:
        return Entry(move, targets, mines, tuple(gains))
    return None


class EntryPlayer(RacePlayer):
    """Keep 117's flag races and all earlier plans ahead of a new detour."""

    def proposal(self, v, old):
        return super().proposal(v, old) or consider(self.actor, v, old)
