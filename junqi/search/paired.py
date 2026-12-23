"""Learn an action comparison on shared hypothetical continuations."""

from random import Random
from zlib import crc32

import torch
from torch import nn

from junqi._engine import raids
from junqi.envs.game import CAMPS
from junqi.models.policy import encode
from junqi.search.sampling import Sampler, opening
from junqi.search.strata import intruder

WORLDS = 8
DEPTH = 8
WIDTH = 16


def shortlist(v, prior, guard):
    """Preserve forced tactics and the quiet endgame policy."""
    if guard.danger or guard.forced or v.quiet >= 24 or intruder(v, guard.known) is None:
        return
    order = sorted(
        ((a, p) for a, p in zip(v.actions, prior, strict=True) if p > 0),
        key=lambda x: (-x[1], x[0]),
    )
    if len(order) >= 2 and order[1][1] < order[0][1] < 0.98:
        return order[:2]


def advance(actor, sims):
    """Roll forward with only the current player's observation."""
    live = [s for s in sims if not s.game.is_terminal()]
    if live:
        views = [s.decision() for s in live]
        ids = actor(encode(views, informed=True)).argmax(1).tolist()
        for s, v, k in zip(live, views, ids, strict=True):
            s.move(v.actions[k])


@torch.no_grad()
def features(actor, v, e, rows, choices):
    """Eight independent draws, shared by the two alternatives.

    The rollout seed is separate from both the teacher and the root search.
    The spatial critic only receives *sampled* states. Never ask the live
    referee for a position or decide separately for each hypothetical army.
    """
    from junqi.search.tree import Simulation

    actions, prior = zip(*choices, strict=True)
    rng = Random(crc32(str((v.board, v.history, "paired")).encode()))
    sampler = Sampler(e, rows)
    own = opening(v)
    sims, data, positions = [], [], []
    for _ in range(WORLDS):
        b = own.copy()
        board = list(v.board)
        guess = sampler.draw(rng)
        for t, rank in guess.items():
            b[t] = -rank
        for x, t in e.at.items():
            board[x] = -guess[t]
        threats = raids(board, v.quiet, actions)
        for move, prob, risk in zip(actions, prior, threats, strict=True):
            sim = Simulation(b, v.history)
            sim.move(move)
            sims.append(sim)
            i, j = move
            result = sim.history[-1][3]
            data.append([
                prob, risk, v.board[i] / 10, i in CAMPS, j in CAMPS,
                j == v.board.index(12) - 10, (i - j) / 60,
                *(int(result == z) for z in range(5)),
            ])

    for ply in range(1, DEPTH + 1):
        if ply > 1:
            advance(actor, sims)
        if ply in (1, 4, DEPTH):
            for sim in sims:
                game = sim.game
                if game.is_terminal():
                    positions.append((1 + game.get_rewards()[0]) / 2)
                else:
                    board, side, _ = game.get_global_state()
                    positions.append(board + [1 - 2 * side])
    live = [p for p in positions if isinstance(p, list)]
    values = iter(actor.search.value(torch.tensor(live)).sigmoid().tolist() if live else [])
    for index, p in enumerate(positions):
        data[index % len(sims)].append(next(values) if isinstance(p, list) else p)
    for row, sim in zip(data, sims, strict=True):
        row.append(sim.game.is_terminal())
    return torch.tensor(data, dtype=torch.float32).reshape(WORLDS, 2, WIDTH)


class PairedValue(nn.Module):
    """Shared action encoder, symmetric context, one score per move."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(WIDTH, 24), nn.SiLU(), nn.Linear(24, 16))
        self.head = nn.Sequential(nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, x):
        h = self.embed(x)
        relative = h - h.flip(-2)
        score = self.head(torch.cat([h, relative], -1)).squeeze(-1).sigmoid()
        # Exact result of a short terminal continuation under the rollout policy.
        return torch.where(x[..., -1].bool(), x[..., -2], score).mean(-2)


def rescore(net, margin, actor, v, prior, e, rows, guard):
    choices = shortlist(v, prior, guard)
    if not choices:
        return prior
    x = features(actor, v, e, rows, choices)
    old, new = net(x).tolist()
    if new - old <= margin:
        return prior
    if getattr(actor.search, "confirm", False):
        from junqi.search.confirm import confirmation

        moves = [a for a, _ in choices]
        report = confirmation(actor, v, e, rows, moves, x[..., 1].mean(0).tolist())
        if not report["accept"]:
            return prior
    result = prior.copy()
    i, j = [v.actions.index(a) for a, _ in choices]
    result[i], result[j] = result[j], result[i]
    return result
