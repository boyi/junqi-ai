"""Keep a live bomb in camp when another officer could outrank all of ours."""

from dataclasses import dataclass

import torch

from junqi._engine import moves
from junqi.agents.inference import neural_prior
from junqi.envs.game import BASES, CAMPS, Action
from junqi.search import margin, paired_reserve, proven_rescue, pursuit
from junqi.search.clean_capture import conceded
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, after
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence

SAMPLES = 24
MODES = ("contact", "strict", "retreat")


def highest(board):
    """Officers outside HQ, whether or not they have a free square this turn."""
    return max(
        (r for i, r in enumerate(board) if i not in BASES and 1 <= r <= 9), default=0
    )


def last(board, cell):
    return (
        cell not in BASES
        and board[cell] == 10
        and not any(
            r == 10 and i not in BASES and i != cell for i, r in enumerate(board)
        )
    )


def eligible(board, move):
    x, j = move
    return (
        board[x] == 10
        and x not in CAMPS
        and j not in BASES
        and board[j] == -13
        and last(board, x)
        and highest(board) < 9
    )


def missed(world, at, target, our_best):
    """Map a sampled *opening* to the survivors of the observed prefix."""
    victim = -world[at[target]]
    return not our_best < victim <= 9 and any(
        cell != target and cell not in BASES and our_best < -world[token] <= 9
        for cell, token in at.items()
    )


@dataclass(frozen=True)
class Offer:
    move: Action
    contact: bool
    votes: int

    def choose(self, mode):
        if mode not in MODES:
            raise ValueError("unknown bomb policy")
        if not self.contact and mode != "retreat":
            return None
        threshold = SAMPLES // (4 if self.contact and mode != "strict" else 2)
        if self.votes >= threshold:
            return self.move


@torch.no_grad()
def assess(base, v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal reference move")
    if not eligible(v.board, old) or v.quiet >= 60:
        return "ineligible", None
    x, target = old
    options = [
        a for a in v.actions if a[0] == x and a[1] in CAMPS and not v.board[a[1]]
    ]
    if not options:
        return "no_camp", None
    e = Evidence(v.history)
    g = Guard(v, e)
    if g.danger or g.forced or g.probes:
        return "urgent", None
    top = highest(v.board)
    if all(top < r <= 9 for r in g.known[target]):
        return "strong_target", None
    options = [a for a in options if a in g.allowed and not conceded(g, a)]
    if not options:
        return "unsafe", None
    safe = sorted(pursuit.screen(v, old, options))
    if not safe:
        return "screen", None
    held = Defence(v, g).check(safe, 3, True)
    if not held:
        return "defence", None

    worlds = paired_reserve.sample(
        base.actor, base.base.nets, v, count=SAMPLES, seed=16601
    )
    if len(worlds) != SAMPLES:
        raise ValueError("incomplete sample")
    votes = sum(missed(b, e.at, target, top) for b in worlds)
    # The bomb must itself still be able to attack the original square.
    # This tests today's geometry, not what the opponent must play next.
    contact = {a for a in held if (a[1], target) in moves(after(g.possible, *a), 0)}
    rows = margin.forecast(base.actor, v, e, g, whole=True)
    prior = neural_prior(base.actor, v)
    best = min(
        sorted(contact or held),
        key=lambda a: (margin.exposed(g, rows, a), -prior[v.actions.index(a)]),
    )
    return "screened", Offer(best, bool(contact), votes)


def propose(base, v, old):
    return assess(base, v, old)[1]


class Player(proven_rescue.Player):
    def __init__(self, base, mode="contact"):
        super().__init__(base)
        if mode not in MODES:
            raise ValueError("unknown bomb policy")
        self.mode = mode

    def change(self, view, move):
        offer = propose(self.base, view, move)
        if offer:
            return offer.choose(self.mode)


def exits(v, old, camp):
    """Guaranteed captures by the spared target outside the bomb's reply range.

    This does not exclude replies by another friendly piece. Every successful
    attacker here beats a piece of rank >= 1, hence has non-engineer movement.
    """
    check(v)
    g = Guard(v, Evidence(v.history))
    target = old[1]
    ranks = g.known[target]
    if max(ranks) > 9 or min(ranks) <= 1:
        return set()
    b = after(g.possible, *camp)
    return {
        j
        for i, j in moves(b, 1)
        if i == target
        and 1 <= b[j] < min(ranks)
        and (camp[1], j) not in moves(after(b, i, j), 0)
    }


class Covered(Player):
    """Keep 140's exchange if the target has a certain capture away from our bomb."""

    def change(self, view, move):
        new = super().change(view, move)
        if new and not exits(view, move, new):
            return new
