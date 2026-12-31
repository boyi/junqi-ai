"""117. Weigh immediate blockade risks against keeping the last piece mobile."""

from copy import copy
from dataclasses import dataclass
from math import fsum

import torch

from junqi._engine import defence_lines, forced_lines, moves
from junqi.envs.game import Action, reconstruct, rotate
from junqi.models.engagement import posterior
from junqi.search import blockade, intruder
from junqi.search.evidence import ORIGINS, Evidence, combat
from junqi.search.flag_probe import ProbePlayer
from junqi.search.guard import entrances
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.sampling import supported


@dataclass(frozen=True)
class Risk:
    move: Action
    ranks: tuple[int, ...]
    mass: float
    depth: int


def last(v, move):
    """Remove the mover and even the enemy blockers. Can anyone else play?"""
    i = move[0]
    if len(v.actions) < 2 or any(x != i for x, _ in v.actions):
        return False
    fixed = [max(x, 0) for x in v.board]
    fixed[i] = 0
    return not moves(fixed, 0)


def exposed(v, move, ev, known):
    """Identities under which every compatible army has a winning reply.

    The enemy knows their own ranks. Which piece can finish the blockade
    need not be the same across armies. Include consumed ranks in matching.
    """
    i, j = move
    token = ev.at[j]
    loss = []
    for rank in sorted(known[j]):
        outcome = combat(v.board[i], rank)
        if outcome not in (2, 3):
            continue
        after = list(v.board)
        after[i] = 0
        if outcome == 3:
            after[j] = 0
        narrowed = copy(ev)
        narrowed.options = {**ev.options, token: {rank}}
        outlook = blockade.replies(after, narrowed, supported(narrowed), False)
        if outlook.always_exposed:
            loss.append(rank)
    return tuple(loss)


@dataclass(frozen=True)
class Race:
    move: Action
    attack_floor: tuple[float, float]
    other_ceiling: tuple[float, float]


def probability(rows, ev, known, j, ranks):
    row = rows[ORIGINS.index(ev.at[j])].tolist()
    total = fsum(row[r - 1] for r in sorted(known[j]))
    if total <= 0:
        return None
    return fsum(row[r - 1] for r in sorted(ranks)) / total


def race(d, options, ev, known, models, constraint):
    """Compare bounds under each model without assuming independent ranks.

    With no constraint, every other move must lose unconditionally. Otherwise
    restrict the original entrance to identities that win the blockade.
    """
    v = d.v
    blocked = d.masks.copy()
    ceilings = (0.0, 0.0)
    if constraint is not None:
        j, lost = constraint
        avoid = known[j].difference(lost)
        if avoid:
            ceilings = tuple(probability(rows, ev, known, j, avoid) for rows in models)
        blocked[j] = sum(1 << r for r in lost)
    for move in options:
        i, k = move
        wins = {r for r in known[k] if combat(v.board[i], r) == 1}
        if not wins:
            continue
        floors = tuple(probability(rows, ev, known, k, wins) for rows in models)
        if not all(
            a is not None and b is not None and a > b
            for a, b in zip(floors, ceilings, strict=True)
        ):
            continue
        # Even if the second gate is weak, require a win against every
        # recapture and counterattack, with no help from hidden identities.
        open_gate = d.masks.copy()
        open_gate[k] = sum(1 << r for r in wins)
        if move not in forced_lines(v.board, open_gate, v.quiet, 2)[1]:
            continue
        # Include every other action in the loss proof, even quiet moves.
        others = [a for a in v.actions if a != move]
        if all(defence_lines(v.board, blocked, v.quiet, others, 3, False)):
            return Race(move, floors, ceilings)
    return None


@torch.no_grad()
def assess(actor, v, old, *, race_only=False):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    if not last(v, old):
        return None
    gates = entrances(v.board.index(-12)) if -12 in v.board else set()
    options = [
        m for m in v.actions if m != old and m[1] in gates and v.board[m[1]] == -13
    ]
    if race_only and not options:
        return None
    # A forced-loss retreat is intentionally absent from this set. Still
    # consider a race, even if the original proposal was a quiet move.
    safe = blockade.replacements(v, old, "exact") if v.board[old[1]] == -13 else set()
    if not safe and not options:
        return None
    ev = Evidence(v.history, stable_sampling=True)
    known = supported(ev)
    lost = exposed(v, old, ev, known) if safe else ()
    search = actor.search
    prior = search.distribution(ev, v.history)
    rows = posterior(search, v, ev, prior)
    mass = probability(rows, ev, known, old[1], lost) if lost else None
    # The score of a draw is a decision threshold, not a guaranteed draw.
    risky = mass is not None and mass > 0.5
    d = Defence(v)
    if options:
        condition = (old[1], lost) if risky and old[1] in gates else None
        if attack := race(d, options, ev, known, (prior, rows), condition):
            return attack
    if race_only or not risky:
        return None
    for depth in (3, 2, 1):
        held = d.check(sorted(safe), depth, True)
        if held:
            return Risk(intruder.select(actor, v, held), lost, mass, depth)
    return None


class MobilePlayer(ProbePlayer):
    """Respect previously committed attacks, probes and defensive lines."""

    race_only = False

    def proposal(self, v, old):
        return assess(self.actor, v, old, race_only=self.race_only)

    def step(self, own, side, first, events, pending=None):
        action, state = super().step(own, side, first, events, pending)
        if pending is not None or state is not None:
            return action, state
        v = reconstruct(own, side, first, events)
        change = self.proposal(v, rotate(action, side))
        return (rotate(change.move, side), None) if change else (action, state)


class RacePlayer(MobilePlayer):
    """Conservative candidate. Leave decisions without both race proofs to 116."""

    race_only = True
