"""A race at a visible flag when two friendly pieces can hit the same gate."""

from dataclasses import dataclass
from math import fsum

import numpy as np
import torch

from junqi._engine import defence_lines, forced_lines
from junqi.envs.game import BASES, Action
from junqi.search.blockade import analyze
from junqi.search.engineer_entry import EntryPlayer, estimates
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard, entrances
from junqi.search.mine_risk import engineers, potential, uncertain
from junqi.search.paired_reply import check
from junqi.search.pursuit import screen
from junqi.search.rescue import Defence


@dataclass(frozen=True)
class Handoff:
    move: Action
    win_floor: tuple[float, float]
    old_ceiling: tuple[float, float]


def certificate(d, gate, exclude, proves, weight):
    """Prove a conditional line and return all rank exclusions it requires.

    First test the mine alone. Otherwise try a restricted set and restore
    high-mass possibilities first. No decision may rely on an empty rank set.
    """
    masks = d.masks.copy()
    masks[gate] = 1 << 11
    if proves(masks):
        return ()
    omitted = []
    bits = sum(1 << r for r in exclude)
    for cell, ranks in d.guard.known.items():
        if cell in BASES or cell == gate or not (masks[cell] & ~bits):
            continue
        masks[cell] &= ~bits
        omitted.extend((cell, r) for r in ranks if r in exclude)
    if not omitted or not proves(masks):
        return None
    needed = []
    for cell, r in sorted(omitted, key=lambda item: (-weight(*item), *item)):
        masks[cell] |= 1 << r
        if not proves(masks):
            masks[cell] &= ~(1 << r)
            needed.append((cell, r))
    return tuple(needed)


def bounds(d, ev, rows, old, options):
    """Bound a forced win and a forced loss separately, with no independence assumption."""
    v = d.v
    i, j = old

    def mass(cell, rank):
        t = ORIGINS.index(ev.at[cell])
        return tuple(float(p[t, rank - 1]) for p in rows)

    def weight(cell, rank):
        return fsum(mass(cell, rank))

    def floor(exceptions):
        # Union bound. A token can be absent from the proof only if its
        # excluded mass is charged against the probability of the mine.
        return tuple(
            max(0.0, p - fsum(mass(*item)[n] for item in exceptions))
            for n, p in enumerate(mass(j, 11))
        )

    if min(mass(j, 11)) <= 0.5:
        return None

    def loses(masks):
        return defence_lines(v.board, masks, v.quiet, [old], 3, False)[0]

    losses = certificate(d, j, (1, 10), loses, weight)
    if losses is None:
        return None
    ceiling = tuple(1 - p for p in floor(losses))
    for move in options:

        def wins(masks, m=move):
            return m in forced_lines(v.board, masks, v.quiet, 3)[1]

        wins_if = certificate(d, j, range(v.board[i], 11), wins, weight)
        if wins_if is None:
            continue
        low = floor(wins_if)
        if all(a > b for a, b in zip(low, ceiling, strict=True)):
            return Handoff(move, low, ceiling)
    return None


@torch.no_grad()
def handoff(actor, v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    if (
        -12 not in v.board
        or not potential(v, old)
        or old[1] not in entrances(v.board.index(-12))
    ):
        return None
    options = engineers(v, old[1])
    if not options:
        return None
    ev = Evidence(v.history, stable_sampling=True)
    g = Guard(v, ev)
    if not uncertain(g, old[1]) or g.probes or g.mates or analyze(v, old).can_win:
        return None
    safe = screen(v, old, options)
    if not safe:
        return None
    try:
        rows = estimates(actor.search, v, ev)
    except (ArithmeticError, np.linalg.LinAlgError):
        return None
    return bounds(Defence(v, g), ev, rows, old, sorted(safe))


class GatePlayer(EntryPlayer):
    def proposal(self, v, old):
        return super().proposal(v, old) or handoff(self.actor, v, old)
