"""An independent set of hidden armies and two reply policies for a proposed switch."""

from random import Random
from zlib import crc32

import torch

from junqi._engine import raids
from junqi.agents.baselines import rule
from junqi.search.paired import advance
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation


WORLDS = 16
MARGIN = 0.025


def samples(v, evidence, rows, actions):
    """Condition only on the acting player's view, never on proposal samples."""
    rng = Random(crc32(str((v.board, v.history, "confirm")).encode()))
    sampler = Sampler(evidence, rows)
    own = opening(v)
    for _ in range(WORLDS):
        guess = sampler.draw(rng)
        layout = own.copy()
        for token, rank in guess.items():
            layout[token] = -rank
        now = list(v.board)
        for cell, token in evidence.at.items():
            now[cell] = -guess[token]
        yield layout, raids(now, v.quiet, actions)


def values(actor, sims):
    """Count a finished game exactly. Evaluate only hypothetical positions."""
    positions = []
    for sim in sims:
        if not sim.game.is_terminal():
            board, side, _ = sim.game.get_global_state()
            positions.append(board + [1 - 2 * side])
    estimates = iter(actor.search.value(torch.tensor(positions)).sigmoid().tolist() if positions else [])
    return [
        (1 + s.game.get_rewards()[0]) / 2 if s.game.is_terminal() else next(estimates)
        for s in sims
    ]


@torch.no_grad()
def confirmation(actor, v, evidence, rows, actions, proposal_risk):
    """A safety veto, a defensive exception, then a paired value comparison.

    The two actions are fixed before any confirmation draws. Neither action
    nor reply policy can be selected separately for a particular army.
    """
    boards, flags = zip(*samples(v, evidence, rows, actions), strict=True)
    risk = torch.tensor(flags, dtype=torch.float32).mean(0).tolist()
    if risk[1] > risk[0]:
        return dict(accept=False, reason="exposure", risk=risk)
    if proposal_risk[1] < proposal_risk[0]:
        # A proposed rescue can have poor material value. The independent
        # draws must also find it no more exposed than the original move.
        return dict(accept=True, reason="defence", risk=risk)

    sims = []
    for _ in range(2):
        for board in boards:
            for move in actions:
                sim = Simulation(board, v.history)
                sim.move(move)
                sims.append(sim)

    estimates = []
    for ply in range(2, 9):
        if ply % 2:
            advance(actor, sims)
        else:
            advance(actor, sims[:2 * WORLDS])
            for sim in sims[2 * WORLDS:]:
                if not sim.game.is_terminal():
                    reply = sim.decision()
                    sim.move(reply.actions[rule(reply)])
        if ply in (4, 8):
            scores = torch.tensor(values(actor, sims)).reshape(2, WORLDS, 2)
            estimates.append(scores.mean(1))
    context = torch.stack(estimates)
    first, second = context.mean((0, 1)).tolist()
    return dict(
        accept=second - first > MARGIN, reason="value", risk=risk,
        # Four-ply then eight-ply. Within each, fast then rule replies.
        estimates=context.tolist(), gain=second - first,
    )
