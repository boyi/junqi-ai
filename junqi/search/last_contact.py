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
    i, j = move
    if v.board[j] != -13 or len(v.actions) < 2 or any(x != i for x, _ in v.actions):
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


def race(d, old, ev, known, lost, models):
    """Only race a revealed flag when retreat still depends on the old fight.

    For each model compare two bounds under its estimated rank marginals.
    No independence assumption on the ranks at the two entrances is needed.
    """
    v = d.v
    if -12 not in v.board:
        return None
    gates = entrances(v.board.index(-12))
    i, j = old
    avoid = known[j].difference(lost)
    if j not in gates or not avoid:
        return None
    ceilings = tuple(probability(rows, ev, known, j, avoid) for rows in models)
    blocked = d.masks.copy()
    blocked[j] = sum(1 << r for r in lost)
    for move in v.actions:
        k = move[1]
        if move == old or k not in gates or v.board[k] != -13:
            continue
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
        # Conversely every other action, including the safe retreat, must
        # allow a forced loss when the original gate defeats the attacker.
        others = [a for a in v.actions if a != move]
        if all(defence_lines(v.board, blocked, v.quiet, others, 3, False)):
            return Race(move, floors, ceilings)
    return None


@torch.no_grad()
def assess(actor, v, old, *, race_only=False):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    if race_only and (
        -12 not in v.board or old[1] not in entrances(v.board.index(-12))
    ):
        return None
    if not last(v, old):
        return None
    safe = blockade.replacements(v, old, "exact")
    if not safe:
        return None
    ev = Evidence(v.history, stable_sampling=True)
    known = supported(ev)
    lost = exposed(v, old, ev, known)
    if not lost:
        return None
    search = actor.search
    prior = search.distribution(ev, v.history)
    rows = posterior(search, v, ev, prior)
    mass = probability(rows, ev, known, old[1], lost)
    # The score of a draw is a decision threshold, not a guaranteed draw.
    if mass is None or not mass > 0.5:
        return None
    d = Defence(v)
    if attack := race(d, old, ev, known, lost, (prior, rows)):
        return attack
    if race_only:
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
