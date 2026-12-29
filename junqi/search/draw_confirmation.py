"""Recheck an attack before giving up a guaranteed half point."""

import torch

from junqi.models.contrast import worlds
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.pursuit import continue_games
from junqi.search.secure_draw import guaranteed
from junqi.search.tree import Simulation

COUNT = 32


@torch.no_grad()
def forecast(actor, v, attack):
    # Keep complete samples, including ties and repeats. Nothing from the
    # ongoing game other than v is available to either simulated player.
    try:
        samples = list(worlds(actor.search, v, tag="hold079", count=COUNT))
    except ArithmeticError:
        # A failed whole-batch inventory constraint cannot justify risk.
        return None
    if [k for k, _ in samples] != [0] * COUNT + [1] * COUNT:
        raise ValueError("incomplete confirmation samples")
    games = []
    for _, army in samples:
        sim = Simulation(army, v.history)
        if sim.decision() != v:
            raise ValueError("confirmation sample changed the observation")
        sim.move(attack)
        games.append(sim)
    live = [s for s in games if not s.game.is_terminal()]
    while live:
        continue_games(actor, live)
        live = [s for s in live if not s.game.is_terminal()]
    return [
        sum(1 + s.game.get_rewards()[0] for s in group) / (2 * COUNT)
        for group in (games[:COUNT], games[COUNT:])
    ]


def confirm(actor, v, original, proposal):
    if v.quiet not in (68, 69):
        return proposal
    quiet = v.actions[original.index(max(original))]
    attack = v.actions[proposal.index(max(proposal))]
    if v.board[quiet[1]] or not v.board[attack[1]]:
        return proposal
    if not guaranteed(v, Guard(v, Evidence(v.history)), quiet):
        return proposal
    # The existing late margin is +0.05 against a certified draw.
    scores = forecast(actor, v, attack)
    return proposal if scores is not None and min(scores) >= 0.55 else original
