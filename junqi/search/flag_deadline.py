"""An emergency contact can be worse than ending the game on quiet ply 70."""

from dataclasses import dataclass
from math import fsum, isfinite

import torch

from junqi.envs.game import Action, reconstruct, rotate
from junqi.models.engagement import posterior
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import ORIGINS, Evidence, combat
from junqi.search.partition_cover import Danger, Defence, check, partition


@dataclass(frozen=True)
class Escape:
    move: Action
    danger: Danger
    contact: float

    def backed(self):
        d = self.danger
        return self.contact > 0.5 and 2 * len(d.ranks) >= len(d.support)


@torch.no_grad()
def escape(actor, v, old):
    """Only override a forced, uncertain attempt to remove the flag attacker."""
    check(v)
    if old not in v.actions:
        raise ValueError("illegal action")
    i, j = old
    if v.quiet != 69 or v.board[j] != -13:
        return None
    quiet = [m for m in v.actions if not v.board[m[1]]]
    if not quiet:
        return None
    d = Defence(v)
    g = d.guard
    if (
        g.danger != {j}
        or g.wins
        or g.saves
        or g.probes
        or old not in g.forced
        or terminal_moves(v, g)[0]
    ):
        return None
    # Preserve any contact with a guaranteed defence. A failed attack leaves
    # the adjacent mobile intruder on the board, with a direct capture.
    contacts = [m for m in v.actions if v.board[m[1]] < 0]
    if d.check(contacts, 1, True):
        return None
    losing = sorted(r for r in g.known[j] if r <= 10 and combat(v.board[i], r) == 2)
    if not losing:
        return None
    risks, _ = partition(d, actor, {j: losing})
    danger = risks[0]
    if danger.weight <= 0.5:
        return None
    evidence = Evidence(v.history, stable_sampling=True)
    search = actor.search
    prior = search.distribution(evidence, v.history)
    row = posterior(search, v, evidence, prior)[ORIGINS.index(evidence.at[j])].tolist()
    mass = fsum(row[r - 1] for r in danger.support)
    if mass <= 0 or any(not isfinite(x) or x < 0 for x in row):
        raise ValueError("invalid contact weights")
    contact = fsum(row[r - 1] for r in losing) / mass
    return Escape(quiet[0], danger, contact)


class Player:
    """Wrap one controller for one game. The replacement must end play."""

    def __init__(self, base, *, single=False):
        self.base = base
        self.actor = base.actor
        self.single = single
        self.offer = None
        self.change = None

    def step(self, own, side, first, events, pending=None):
        if self.change is not None:
            raise ValueError("play continued after quiet ply 70")
        move, post = self.base.step(own, side, first, events, pending)
        if self.offer or len(events) < 69 or any(e[3] for e in events[-69:]):
            return move, post
        v = reconstruct(own, side, first, events)
        old = rotate(move, side)
        option = escape(self.actor, v, old)
        if not option:
            return move, post
        self.offer = (len(events), old, option)
        # One opportunity per game. A veto preserves all future base decisions.
        if not self.single and not option.backed():
            return move, post
        self.change = self.offer
        return rotate(option.move, side), None
