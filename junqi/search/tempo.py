"""Reconsider a deferred move after a two-turn flag rescue, using the new view."""

from dataclasses import dataclass
from math import fsum
from random import Random
from zlib import crc32

import torch

from junqi._engine import attack_support, relays
from junqi.agents.inference import probabilities
from junqi.envs.game import Action, reconstruct, rotate
from junqi.models.engagement import posterior
from junqi.models.policy import encode, load_actor
from junqi.search import intruder
from junqi.search.balanced import assignments
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.matched import starts
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import estimates

DRAWS = 16
SEEDS = (1103, 1104)


@dataclass(frozen=True)
class Pending:
    cover: intruder.Cover
    deferred: Action


@dataclass(frozen=True)
class Panel:
    gain: float
    new_threats: int
    weaker_attack: bool

    @property
    def prefers_return(self):
        return self.gain > 0 and not self.new_threats and not self.weaker_attack


@dataclass(frozen=True)
class Decision:
    move: Action
    pending: Pending | None = None
    panels: tuple[Panel, ...] = ()


def candidates(v, current, alternative):
    """The first intervention is untouched. At the next turn require a full hold."""
    check(v)
    if current not in v.actions:
        raise ValueError("illegal current move")
    if alternative == current or alternative not in v.actions or len(v.history) < 2:
        return False
    j = alternative[1]
    if Evidence(v.history[:-2]).at.get(j) != Evidence(v.history).at.get(j):
        return False
    d = Defence(v)
    if alternative not in choices(v, guard=d.guard) or alternative in d.guard.hangs:
        return False
    if not d.check([alternative], 1, True) or d.check([alternative], 3, False):
        return False
    for depth in (2, 3):
        if d.check([current], depth, True) and not d.check([alternative], depth, True):
            return False
    return True


def draw(v, ev, rows, seed):
    """Complete original armies, including pieces already removed by combat."""
    try:
        batch = assignments(v, ev, rows, tag=seed, count=DRAWS)
    except ArithmeticError:
        rng = Random(crc32(repr((seed, v.board, v.history)).encode()))
        sampler = Sampler(ev, rows)
        batch = [
            [a[t] for t in ORIGINS] for a in (sampler.draw(rng) for _ in range(DRAWS))
        ]
    for ranks in batch:
        board = opening(v)
        for t, r in zip(ORIGINS, ranks, strict=True):
            board[t] = -r
        yield board


def advance(actor, sims):
    # Identical private observations must take the same move. No sampled rank
    # or value estimate enters the choice of a simulated reply.
    groups = {}
    for s in sims:
        if not s.game.is_terminal():
            groups.setdefault(s.decision(), []).append(s)
    if groups:
        indices = actor(encode(list(groups), informed=True)).argmax(1).tolist()
        for (u, group), k in zip(groups.items(), indices, strict=True):
            for s in group:
                s.move(u.actions[k])


def compare(actor, v, ev, rows, pair, seed):
    boards = list(draw(v, ev, rows, seed))
    sims = list(starts(v, *pair, boards))
    # Exact tactics on hypothetical boards are vetoes only, never the
    # opponent's choice of move or a promise about the real hidden board.
    worlds = []
    for b in boards:
        position = list(v.board)
        for cell, t in ev.at.items():
            position[cell] = b[t]
        worlds.append(position)
    threats = sum(not a and b for a, b in (relays(w, v.quiet, pair) for w in worlds))
    (wins, shared), (other, common) = attack_support(v.board, v.quiet, worlds, pair)
    weaker = shared and (not common or wins > other)
    for _ in range(7):
        advance(actor, sims)
    scores = list(estimates(actor.search, sims))
    gain = fsum(b - a for a, b in zip(scores[::2], scores[1::2], strict=True)) / DRAWS
    return Panel(gain, threats, weaker)


@torch.no_grad()
def reconsider(actor, v, current, alternative):
    if not candidates(v, current, alternative):
        return Decision(current)
    ev = Evidence(v.history, stable_sampling=True)
    prior = actor.search.distribution(ev, v.history)
    rows = posterior(actor.search, v, ev, prior).tolist()
    pair = [current, alternative]
    panels = tuple(compare(actor, v, ev, rows, pair, seed) for seed in SEEDS)
    return Decision(
        alternative if all(x.prefers_return for x in panels) else current, panels=panels
    )


def decide(actor, v, old, pending=None):
    cover = pending.cover if pending else None
    q = intruder.decide(actor, v, old, cover)
    if pending:
        # intruder.resume has checked the old view and actual intervention.
        if pending.deferred not in cover.previous.actions:
            raise ValueError("invalid deferred move")
        return reconsider(actor, v, q.move, pending.deferred)
    return Decision(q.move, Pending(q.plan, old) if q.plan else None)


class TempoPlayer:
    """One private state per seat. Start with None and discard it at game end."""

    def __init__(self, path):
        self.actor = load_actor(path)

    def step(self, own, side, first, events, pending=None):
        v = reconstruct(own, side, first, events)
        p = probabilities(self.actor, v)
        q = decide(self.actor, v, v.actions[p.index(max(p))], pending)
        return rotate(q.move, side), q.pending
