"""Ask whether the same defence pays for itself on two sets of plausible armies."""

from dataclasses import dataclass

import torch

from junqi.models.engagement import posterior
from junqi.search import matched, relay_guard, tempo
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from scripts import conditional192

SEEDS = (19301, 19302)


@dataclass(frozen=True)
class Panel:
    engineers: int
    gain_if_true: float
    gain_if_false: float

    @property
    def gain(self):
        return self.gain_if_true + self.gain_if_false


def accepts(panels):
    # Require agreement and a combined margin greater than flipping one
    # sampled win into a loss in the paired score difference.
    return (
        len(panels) == 2
        and min(p.gain for p in panels) > 0
        and sum(p.gain for p in panels) > 2
    )


def panel(actor, v, ev, suspects, old, new, rows, seed):
    # Both moves use the exact same completed inventories. The sampled
    # identities are labels for aggregating scores, never inputs to a move.
    boards = list(tempo.draw(v, ev, rows.tolist(), seed))
    scores = matched.fast(actor, v, old, new, boards)
    count = 0
    gains = [0.0, 0.0]
    for board, (a, b) in zip(boards, scores, strict=True):
        engineer = any(board[ev.at[x]] == -1 for x in suspects)
        count += int(engineer)
        gains[engineer] += b - a
    return Panel(count, gains[1], gains[0])


@torch.no_grad()
def assess(actor, v, old):
    check(v)
    d = conditional192.possible(v, old)
    if not d:
        return
    new = relay_guard.choose(actor, d)
    if new is None or old == new:
        return
    suspects = tuple(conditional192.attackers(d, old))
    ev = Evidence(v.history, stable_sampling=True)
    prior = actor.search.distribution(ev, v.history)
    contact = posterior(actor.search, v, ev, prior)
    panels = tuple(
        panel(actor, v, ev, suspects, old, new, rows, seed)
        for rows, seed in zip((prior, contact), SEEDS, strict=True)
    )
    return new, panels


def robust(panels):
    """Require each belief model's advantage to survive the same perturbation."""
    return len(panels) == 2 and all(p.gain > 2 for p in panels)
