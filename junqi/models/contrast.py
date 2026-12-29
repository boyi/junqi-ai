"""Learn how much each imagined army and each search horizon should count."""

import torch
from torch import nn

from junqi.models.engagement import posterior
from junqi.search.balanced import assignments
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.pursuit import continue_games
from junqi.search.sampling import opening
from junqi.search.tree import Simulation, estimates

SAMPLES = 16
# Two four-way battle results, board source and three pairs of leaf values.
WIDTH = 15


def event(line):
    """Loss in battle, exchange, lost on the response, or held the square."""
    first = line[0]
    if first[3] in (2, 3):
        return first[3] - 2
    if len(line) > 1 and line[1][2] == first[2] and line[1][3] in (1, 3):
        return 2
    return 3


@torch.no_grad()
def worlds(search, v, *, tag="paired063", count=SAMPLES):
    ev = Evidence(v.history, stable_sampling=True)
    prior = search.distribution(ev, v.history)
    learned = posterior(search, v, ev, prior).tolist()
    flat = [[1.0] * 12 for _ in ORIGINS]
    # Share the seed across the two distributions and each sample across moves.
    # Distinct distributions need not give the same sequence of rank assignments.
    for source, rows in enumerate((learned, flat)):
        for ranks in assignments(v, ev, rows, tag=tag, count=count):
            b = opening(v)
            for pos, rank in zip(ORIGINS, ranks, strict=True):
                b[pos] = -rank
            yield source, b


@torch.no_grad()
def rollout(actor, v, moves, *, tag="paired063", full_through=1):
    """Optionally run frozen search for an offline diagnostic, counting the candidate as ply one."""
    if type(full_through) is not int or not 1 <= full_through <= 8:
        raise ValueError("expected a search depth between 1 and 8")
    if full_through > 1 and actor.search.contrast is not None:
        raise ValueError("use the frozen base actor for full replies")
    if (
        len(moves) != 2
        or moves[0] == moves[1]
        or not all(m in v.actions for m in moves)
    ):
        raise ValueError("expected two distinct legal actions")
    recapture = getattr(actor.search, "recapture", None)
    if recapture is not None:
        from junqi.models.recapture import combine, simulate

        return combine(*simulate(actor, v, moves, tag), recapture[0])
    sims = []
    rows = []
    for source, b in worlds(actor.search, v, tag=tag):
        rows.append([0.0] * 8 + [float(1 - source)])
        for move in moves:
            sim = Simulation(b, v.history)
            if sim.decision() != v:
                raise ValueError("sample changed the acting player's observation")
            sim.move(move)
            sims.append(sim)
    cache = {}
    for ply in range(2, 9):
        if ply <= full_through:
            from junqi.agents.inference import probabilities

            for sim in sims:
                if sim.game.is_terminal():
                    continue
                view = sim.decision()
                if view not in cache:
                    scores = probabilities(actor, view)
                    cache[view] = view.actions[scores.index(max(scores))]
                sim.move(cache[view])
        elif ply <= 4 and getattr(actor.search, "entry_replies", None) is not None:
            from junqi.models.entry_replies import advance

            advance(actor, actor.search.entry_replies, sims)
        else:
            continue_games(actor.search.replies if ply <= 3 else actor, sims)
        if ply not in (2, 4, 8):
            continue
        values = list(estimates(actor.search, sims))
        for i, row in enumerate(rows):
            if ply == 2:
                for j in range(2):
                    row[4 * j + event(sims[2 * i + j].prefix)] = 1.0
            row.extend(values[2 * i : 2 * i + 2])
    return torch.tensor(rows, dtype=torch.float32)


class ContrastValue(nn.Module):
    """Pool simulated outcomes, then regress the value of changing the move."""

    def __init__(self):
        super().__init__()
        self.mass = nn.Linear(9, 1, bias=False)
        self.horizon = nn.Parameter(torch.zeros(3))
        self.correction = nn.Linear(8, 1)
        nn.init.zeros_(self.mass.weight)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def components(self, x):
        logits = self.mass(x[..., :9]).squeeze(-1)
        weights = logits.softmax(-1)
        # A small uniform mixture keeps the positive tail represented.
        weights = 0.9 * weights + 0.1 / x.size(-2)
        mean = weights.unsqueeze(1).bmm(x).squeeze(1)
        reply = mean[:, :8]
        delta = mean[:, 10::2] - mean[:, 9::2]
        return delta, reply

    def forward(self, x):
        delta, reply = self.components(x)
        value = (delta * self.horizon.softmax(-1)).sum(-1)
        gain = value + self.correction(reply).squeeze(-1)
        return gain.clamp(-1, 1), reply.reshape(-1, 2, 4)
