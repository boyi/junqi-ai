"""Extend a flag defence when a known engineer can open a second attack."""

import torch

from junqi._engine import extended_defence, moves
from junqi.agents.inference import neural_prior
from junqi.envs.game import reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search import flank, mine_guard
from junqi.search.advance140 import State
from junqi.search.evidence import combat
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.tree import Simulation
from junqi.training.branches import finish


def exposed(v, old):
    """Cheap filter on the masked board, before the inventory calculation."""
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    if v.board[old[1]] or v.quiet >= 66 or len(v.actions) < 2:
        return False
    gate = v.board.index(12) - 5
    return v.board[gate] == 11 and -13 in v.board[45:55]


def engineer(d, old):
    """The engineer can take the mine. Each recapture allows a second entry."""
    b = list(d.v.board)
    gate = b.index(12) - 5
    for i, ranks in d.guard.known.items():
        # Only moves that even the least mobile compatible rank can play.
        b[i] = -max(ranks)
    b[old[1]], b[old[0]] = b[old[0]], 0
    for x, j in moves(b, 1):
        if j != gate or d.guard.known[x] != {1}:
            continue
        home = b.copy()
        home[x], home[j] = 0, -1
        guards = [i for i, z in moves(home, 0) if z == j]
        if guards and all(follows(d, home, i, j) for i in guards):
            return x


def follows(d, home, i, gate):
    away = home.copy()
    # A bomb or another engineer trades. An officer stays on the gate.
    rank = home[i] if combat(home[i], 1) == 1 else 0
    away[i], away[gate] = 0, rank
    return any(
        j == gate and (not rank or all(combat(r, rank) == 1 for r in d.guard.known[x]))
        for x, j in moves(away, 1)
    )


def alarm(v, old):
    if not exposed(v, old):
        return
    d = Defence(v)
    g = d.guard
    if g.forced or g.probes or g.danger or engineer(d, old) is None:
        return
    # Geometry alone says nothing about our counterattack. Require both
    # the old two-turn cover and a separate unconditional loss proof.
    if mine_guard.holds(d, old, 2) and extended_defence(
        v.board, d.masks, v.quiet, old, 3, False, 20000
    ):
        return d


def candidates(d):
    return [m for m in d.v.actions if m in d.guard.allowed and m not in d.guard.hangs]


def eligible(state):
    # A three-turn universal cover subsumes up to two remaining replies
    # of a rank-conditional flank defence. Leave every other plan untouched.
    return state is None or (
        isinstance(state, State)
        and state.promise is None
        and (state.base is None or isinstance(state.base, flank.Pledge))
    )


def choose(actor, d, *, simulate=False):
    v = d.v
    prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    options = []
    for m in sorted(candidates(d), key=prior.get, reverse=True):
        if mine_guard.holds(d, m, 3, 30000):
            if not simulate:
                return m
            options.append(m)
            if len(options) == 8:
                break
    if options:
        return compare(actor, v, options) if len(options) > 1 else options[0]


def compare(actor, v, options):
    """Play all covered alternatives against the same eight sampled armies."""
    boards = draws(v, 8, 19101)
    sims = []
    for board in boards:
        for m in options:
            sim = Simulation(board, v.history)
            if sim.decision() != v:
                raise ValueError("different information set")
            sim.move(m)
            sims.append(sim)
    scores = finish(actor, sims)
    index = max(range(len(options)), key=lambda i: sum(scores[i :: len(options)]))
    return options[index]


class Cover(mine_guard.Pending):
    """First move of a fresh cover. 190 follows through using Pending."""


class Player:
    """Run on top of 190, keeping the defence horizon in the match state."""

    def __init__(self, base, *, simulate=False):
        self.simulate = simulate
        self.base = base
        self.actor = base.actor

    @torch.no_grad()
    def step(self, own, seat, first, h, pending=None):
        a, post = self.base.step(own, seat, first, h, pending)
        if not eligible(pending) or not isinstance(post, State) or not eligible(post):
            return a, post
        v = reconstruct(own, seat, first, h)
        old = rotate(a, seat)
        d = alarm(v, old)
        if d:
            m = choose(self.actor, d, simulate=self.simulate)
            if m is not None and m != old:
                keep = State(warned=post.warned, early=post.early)
                return rotate(m, seat), Cover(keep, v, m, 2)
        return a, post
