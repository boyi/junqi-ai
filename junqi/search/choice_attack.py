"""119. Require cover for a reserve engineer sent against a suspected mine."""

from copy import copy
from dataclasses import dataclass

import numpy as np
import torch

from junqi._engine import attack_support, moves, relays
from junqi.agents.inference import neural_prior
from junqi.envs.game import Action
from junqi.models.choice_belief import distribution, load
from junqi.search.blockade import analyze
from junqi.search.engineer_entry import estimates
from junqi.search.engineer_race import GatePlayer
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.joint import MINES
from junqi.search.matched import complete, starts
from junqi.search.mine_risk import engineers, potential, uncertain
from junqi.search.paired_reply import check
from junqi.search.pursuit import screen
from junqi.search.sampling import Sampler, supported
from junqi.search.tempo import advance


@dataclass(frozen=True)
class Relief:
    move: Action
    probability: float
    gains: tuple[float, float]


def covered(v, old, move, ev):
    """If the target is a mine, can a stronger officer take our engineer?

    Only ranks above the original attacker and below a bomb can win both
    exchanges outright. They all have identical ordinary movement.
    """
    i, j = old
    if v.board[i] == 9:
        return True
    conditional = copy(ev)
    conditional.options = {**ev.options, ev.at[j]: {11}}
    known = supported(conditional)
    board = [-2 if r == -13 else r for r in v.board]
    board[move[0]], board[j] = 0, 1
    return not any(
        t == j and any(v.board[i] < r <= 9 for r in known[a])
        for a, t in moves(board, 1)
    )


def gain(actor, v, ev, rows, probabilities, pair):
    try:
        boards = complete(
            v, Sampler(ev, rows.tolist()), probabilities.tolist(), seed=1191, count=24
        )
    except ValueError:
        return None
    worlds = []
    for board in boards:
        w = list(v.board)
        for cell, t in ev.at.items():
            w[cell] = board[t]
        before, after = relays(w, v.quiet, pair)
        if after and not before:
            return None
        worlds.append(w)
    (a, shared), (b, common) = attack_support(v.board, v.quiet, worlds, pair)
    if shared and (not common or a > b):
        return None
    sims = list(starts(v, *pair, boards))
    for _ in range(256):
        if all(s.game.is_terminal() for s in sims):
            break
        advance(actor, sims)
    if not all(s.game.is_terminal() for s in sims):
        return None
    rewards = [s.game.get_rewards()[0] for s in sims]
    return (sum(rewards[1::2]) - sum(rewards[::2])) / 2


@torch.no_grad()
def consider(actor, nets, v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    j = old[1]
    if not potential(v, old) or not (options := engineers(v, j)):
        return None
    ev = Evidence(v.history, stable_sampling=True)
    g = Guard(v, ev)
    if not uncertain(g, j) or g.probes or g.mates or analyze(v, old).can_win:
        return None
    probs = distribution(nets, v.history)
    risk = float(probs @ MINES[:, j].double())
    if risk <= 0.5:
        return None
    pool = [m for m in sorted(screen(v, old, options)) if covered(v, old, m, ev)]
    if not pool:
        return None
    prior = neural_prior(actor, v)
    move = max(pool, key=lambda m: prior[v.actions.index(m)])
    gains = []
    try:
        for rows in estimates(actor.search, v, ev):
            value = gain(actor, v, ev, rows, probs, (old, move))
            if value is None or value < 0:
                return None
            gains.append(value)
    except (ArithmeticError, np.linalg.LinAlgError):
        return None
    if sum(gains) > 0:
        return Relief(move, risk, tuple(gains))
    return None


class ChoicePlayer(GatePlayer):
    """Preserve all earlier overrides, including the certified flag race."""

    def __init__(self, base, path, weights, *, choice):
        super().__init__(base, path, weights)
        self.nets = load(choice)

    def proposal(self, v, old):
        return super().proposal(v, old) or consider(self.actor, self.nets, v, old)
